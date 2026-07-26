// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::BTreeMap, sync::Arc};

use arrow_schema::{DataType, Schema};
use lance_core::{Error, Result};

/// Top-level columns requested as Arrow views for this read. Names let a
/// fragment apply the same request to each file's subset of its columns.
#[derive(Debug, Clone, Default)]
pub struct ViewProjection(Option<Arc<BTreeMap<String, DataType>>>);

impl ViewProjection {
    /// Select the view layouts in a requested output schema. Only the Arrow
    /// layout may change; field order, names, nullability and metadata must match.
    ///
    /// ```
    /// # use arrow_schema::{DataType, Field, Schema};
    /// # use lance_encoding::decoder::ViewProjection;
    /// let stored = Schema::new(vec![Field::new("name", DataType::Utf8, true)]);
    /// let requested = Schema::new(vec![Field::new("name", DataType::Utf8View, true)]);
    /// let views = ViewProjection::try_new(&stored, &requested)?;
    /// let mut output = stored;
    /// views.apply(&mut output)?;
    /// assert_eq!(output, requested);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn try_new(projected: &Schema, requested: &Schema) -> Result<Self> {
        let layouts: BTreeMap<_, _> = requested
            .fields
            .iter()
            .filter(|field| matches!(field.data_type(), DataType::Utf8View | DataType::BinaryView))
            .map(|field| (field.name().clone(), field.data_type().clone()))
            .collect();
        let views = Self((!layouts.is_empty()).then(|| Arc::new(layouts)));
        let mut output = projected.clone();
        views.apply(&mut output)?;
        if output != *requested {
            return Err(Error::invalid_input(format!(
                "Requested schema {requested} must match projection {projected} except for Utf8View and BinaryView layouts"
            )));
        }
        Ok(views)
    }

    /// Apply this request to the fields present in a file or subprojection.
    pub fn apply(&self, schema: &mut Schema) -> Result<()> {
        let Some(layouts) = &self.0 else {
            return Ok(());
        };
        let mut fields = None;
        for (index, field) in schema.fields.iter().enumerate() {
            if let Some(ty) = layouts.get(field.name()) {
                if !matches!(
                    (field.data_type(), ty),
                    (DataType::Utf8, DataType::Utf8View) | (DataType::Binary, DataType::BinaryView)
                ) {
                    return Err(Error::invalid_input(format!(
                        "Cannot read {} ({}) as {ty}",
                        field.name(),
                        field.data_type()
                    )));
                }
                fields.get_or_insert_with(|| schema.fields.to_vec())[index] =
                    Arc::new(field.as_ref().clone().with_data_type(ty.clone()));
            }
        }
        if let Some(fields) = fields {
            schema.fields = fields.into();
        }
        Ok(())
    }

    /// Whether all projected columns retain their stored layouts.
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Field;

    #[test]
    fn rejects_unrelated_requested_type() {
        let stored = Schema::new(vec![Field::new("n", DataType::Int64, true)]);
        let requested = Schema::new(vec![Field::new("n", DataType::Utf8View, true)]);
        assert!(matches!(ViewProjection::try_new(&stored, &requested),
            Err(Error::InvalidInput { source, .. }) if source.to_string().contains("Cannot read n (Int64) as Utf8View")));
    }
}
