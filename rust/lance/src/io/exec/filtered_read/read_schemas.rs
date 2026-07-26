// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Schema as ArrowSchema, SchemaRef};
use datafusion::functions::string::contains::ContainsFunc;
use datafusion_physical_expr::expressions::{CastExpr, Column};
use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use lance_core::Result;
use lance_core::datatypes::{Projection, Schema};
use lance_file::reader::ViewProjection;

use crate::dataset::Dataset;
use crate::dataset::fragment::FragmentOpenCache;

/// Schemas derived from one read projection of a scan, shared by every
/// fragment read with it.
pub(super) struct FragmentReadSchemas {
    pub(super) output_schema: SchemaRef,
    pub(super) output_read_schema: Arc<Schema>,
    // What fragments open; also the projection `open_cache` is built for
    pub(super) read_schema: Arc<Schema>,
    pub(super) has_blob_v2_binary: bool,
    pub(super) materialize_blob_v2_binary: bool,
    pub(super) open_cache: Arc<FragmentOpenCache>,
}

impl FragmentReadSchemas {
    pub(super) fn new(
        dataset: &Arc<Dataset>,
        read_projection: &Projection,
        output_schema: SchemaRef,
        materialize_blob_v2_binary: bool,
        filter: Option<&dyn PhysicalExpr>,
        output: &Projection,
    ) -> Result<Self> {
        let output_read_schema = Arc::new(read_projection.to_schema());
        let bare_read_schema = read_projection.to_bare_schema();
        let has_blob_v2_binary =
            crate::dataset::blob::schema_has_blob_v2_binary_view(&bare_read_schema);
        let read_schema = Arc::new(if has_blob_v2_binary {
            crate::dataset::blob::blob_v2_descriptor_schema(&bare_read_schema)
        } else {
            bare_read_schema
        });
        let mut open_cache = FragmentOpenCache::new(dataset.manifest.clone(), read_schema.clone());
        if let Some(filter) = filter
            && !read_schema.fields_pre_order().any(|f| f.is_blob_v2())
        {
            open_cache =
                open_cache.with_preferred_views(predicate_views(filter, &read_schema, output)?);
        }
        Ok(Self {
            output_schema,
            output_read_schema,
            open_cache: Arc::new(open_cache),
            read_schema,
            has_blob_v2_binary,
            materialize_blob_v2_binary: materialize_blob_v2_binary && has_blob_v2_binary,
        })
    }
}

/// A column used more than once must be compatible with every consumer.
/// The built-in contains kernel coerces both strings at execution, so it
/// accepts a view even when the session planned it against an offset string.
fn predicate_views(
    filter: &dyn PhysicalExpr,
    read: &Schema,
    output: &Projection,
) -> Result<ViewProjection> {
    fn collect_uses<'a>(expr: &'a dyn PhysicalExpr, uses: &mut HashMap<&'a str, Option<DataType>>) {
        let view = if expr
            .downcast_ref::<ScalarFunctionExpr>()
            .is_some_and(|func| func.fun().inner().downcast_ref::<ContainsFunc>().is_some())
        {
            Some(&DataType::Utf8View)
        } else {
            expr.downcast_ref::<CastExpr>().map(|cast| cast.cast_type())
        };
        for child in expr.children() {
            if let Some(column) = child.downcast_ref::<Column>() {
                let previous = uses.entry(column.name()).or_insert_with(|| view.cloned());
                if previous.as_ref() != view {
                    *previous = None;
                }
            } else {
                collect_uses(child.as_ref(), uses);
            }
        }
    }
    let mut uses = HashMap::new();
    collect_uses(filter, &mut uses);
    let mut stored = Vec::new();
    let mut requested = Vec::new();
    for field in &read.fields {
        let Some(Some(view)) = uses.get(field.name.as_str()) else {
            continue;
        };
        if !output.contains_field_id(field.id)
            && matches!(
                (field.data_type(), view),
                (DataType::Utf8, DataType::Utf8View) | (DataType::Binary, DataType::BinaryView)
            )
        {
            let field = arrow_schema::Field::from(field);
            requested.push(field.clone().with_data_type(view.clone()));
            stored.push(field);
        }
    }
    ViewProjection::try_new(&ArrowSchema::new(stored), &ArrowSchema::new(requested))
}
