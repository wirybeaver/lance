// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::{
    DataType, Field as ArrowField, FieldRef, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use lance_arrow::json::{arrow_json_to_lance_json, convert_json_columns, has_arrow_json_fields};
use lance_core::Result;

/// Returns the physical field when it contains view arrays, including nested ones.
fn physical_field(field: &ArrowField) -> Option<ArrowField> {
    let data_type = match field.data_type() {
        DataType::Utf8View => DataType::Utf8,
        DataType::BinaryView => DataType::Binary,
        DataType::Struct(fields) => {
            let mut physical_fields = None;
            for (index, child) in fields.iter().enumerate() {
                if let Some(physical) = physical_field(child) {
                    physical_fields.get_or_insert_with(|| fields.to_vec())[index] =
                        Arc::new(physical);
                }
            }
            DataType::Struct(physical_fields?.into())
        }
        DataType::ListView(child) => DataType::List(physical_or_original(child)),
        DataType::LargeListView(child) => DataType::LargeList(physical_or_original(child)),
        DataType::List(child) => DataType::List(Arc::new(physical_field(child)?)),
        DataType::LargeList(child) => DataType::LargeList(Arc::new(physical_field(child)?)),
        DataType::FixedSizeList(child, size) => {
            DataType::FixedSizeList(Arc::new(physical_field(child)?), *size)
        }
        DataType::Map(entries, sorted) => {
            DataType::Map(Arc::new(physical_field(entries)?), *sorted)
        }
        _ => return None,
    };
    Some(field.clone().with_data_type(data_type))
}

fn physical_or_original(field: &FieldRef) -> FieldRef {
    physical_field(field)
        .map(Arc::new)
        .unwrap_or_else(|| field.clone())
}

/// Converts between the Arrow representations callers use and the ones Lance
/// stores: Arrow JSON text ↔ Lance JSONB, and view arrays → offset
/// arrays.
///
/// Fragment writes convert before dictionary admission. Direct file writes
/// use the same conversion when they receive logical arrays.
#[derive(Debug, Clone)]
pub struct SchemaAdapter {
    offset_schema: ArrowSchemaRef,
    view_columns: Vec<usize>,
    has_json: bool,
}

impl SchemaAdapter {
    /// Plan view casts once for all batches of the logical schema.
    pub fn new(logical_schema: ArrowSchemaRef) -> Self {
        let mut fields = None;
        let mut view_columns = Vec::new();
        for (index, field) in logical_schema.fields.iter().enumerate() {
            if let Some(physical) = physical_field(field) {
                fields.get_or_insert_with(|| logical_schema.fields.to_vec())[index] =
                    Arc::new(physical);
                view_columns.push(index);
            }
        }
        let offset_schema = match fields {
            Some(fields) => Arc::new(ArrowSchema::new_with_metadata(
                fields,
                logical_schema.metadata.clone(),
            )),
            None => logical_schema,
        };
        let has_json = offset_schema
            .fields
            .iter()
            .any(|f| has_arrow_json_fields(f));
        Self {
            offset_schema,
            view_columns,
            has_json,
        }
    }

    /// Determine if the logical schema includes fields that require physical conversion.
    pub fn requires_physical_conversion(&self) -> bool {
        self.has_json || !self.view_columns.is_empty()
    }

    pub fn to_physical_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        Ok(self.convert_batch(batch)?)
    }

    fn convert_batch(
        &self,
        mut batch: RecordBatch,
    ) -> std::result::Result<RecordBatch, arrow_schema::ArrowError> {
        // JSON conversion walks offset lists, so gather list views first.
        if !self.view_columns.is_empty() {
            let (_, mut columns, _) = batch.into_parts();
            for &index in &self.view_columns {
                columns[index] =
                    arrow_cast::cast(&columns[index], self.offset_schema.field(index).data_type())?;
            }
            batch = RecordBatch::try_new(self.offset_schema.clone(), columns)?;
        }
        if self.has_json {
            convert_json_columns(&batch)
        } else {
            Ok(batch)
        }
    }

    /// Wrap a synchronous [`RecordBatchReader`] so each batch is converted from
    /// its logical form to the physical form Lance stores on disk (Arrow JSON →
    /// Lance JSON, view types → offset types). Returns the reader unchanged when
    /// no field needs conversion.
    pub fn to_physical_reader(
        &self,
        reader: Box<dyn RecordBatchReader + Send>,
    ) -> Box<dyn RecordBatchReader + Send> {
        if !self.requires_physical_conversion() {
            return reader;
        }
        let mut schema = self.offset_schema.clone();
        if self.has_json {
            let fields = schema
                .fields
                .iter()
                .map(|field| {
                    if has_arrow_json_fields(field) {
                        Arc::new(arrow_json_to_lance_json(field))
                    } else {
                        field.clone()
                    }
                })
                .collect();
            Arc::make_mut(&mut schema).fields = fields;
        }
        let adapter = self.clone();
        let converted = reader.map(move |batch| adapter.convert_batch(batch?));
        Box::new(RecordBatchIterator::new(converted, schema))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, LargeListViewArray, StringArray, StringViewArray, StructArray};
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::ARROW_JSON_EXT_NAME;

    #[test]
    fn nested_views_and_json_reader_schema_matches_batches() {
        let fields = vec![
            Arc::new(ArrowField::new("name", DataType::Utf8View, true)),
            Arc::new(
                ArrowField::new("document", DataType::Utf8, true).with_metadata(
                    std::collections::HashMap::from([(
                        ARROW_EXT_NAME_KEY.to_string(),
                        ARROW_JSON_EXT_NAME.to_string(),
                    )]),
                ),
            ),
        ];
        let values = StructArray::new(
            fields.into(),
            vec![
                Arc::new(StringViewArray::from(vec![
                    Some("a sufficiently long view"),
                    None,
                ])),
                Arc::new(StringArray::from(vec![Some(r#"{"a":1}"#), None])),
            ],
            None,
        );
        let values = LargeListViewArray::new(
            Arc::new(ArrowField::new_list_field(values.data_type().clone(), true)),
            vec![1, 0].into(),
            vec![1, 2].into(),
            Arc::new(values),
            None,
        );
        let field = ArrowField::new("data", values.data_type().clone(), true).with_metadata(
            std::collections::HashMap::from([("custom".to_string(), "preserved".to_string())]),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
        let adapter = SchemaAdapter::new(schema.clone());
        assert!(adapter.requires_physical_conversion());
        let mut reader = adapter.to_physical_reader(Box::new(RecordBatchIterator::new(
            [Ok(batch.clone())],
            schema,
        )));
        let converted = reader.next().unwrap().unwrap();
        assert_eq!(converted.schema(), reader.schema());
        assert_eq!(converted, adapter.to_physical_batch(batch).unwrap());
        let DataType::LargeList(item) = converted.schema().field(0).data_type().clone() else {
            panic!("expected an offset list");
        };
        let DataType::Struct(fields) = item.data_type() else {
            panic!("expected a struct");
        };
        assert_eq!(fields[0].data_type(), &DataType::Utf8);
        assert_eq!(fields[1].data_type(), &DataType::LargeBinary);
        assert_eq!(
            converted.schema().field(0).metadata()["custom"],
            "preserved"
        );
        assert!(!SchemaAdapter::new(converted.schema()).requires_physical_conversion());
    }
}
