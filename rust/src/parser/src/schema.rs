// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Views of tool parameter JSON schemas.
//!
//! Tool parsers coerce generated parameter values by their schema, and output
//! grammars constrain the same values by it. Both read the schemas through
//! [`SchemaRoot`], so they agree on which schema each key of an object takes
//! ([`ObjectSchema`]) and on which JSON types a value may take
//! ([`SchemaRoot::options`]).

use std::borrow::Cow;
use std::collections::HashSet;

use serde_json::{Map, Value, json};

/// Bound on `$ref` and combinator nesting within one value, which keeps a long
/// chain of references from overflowing the stack.
const MAX_SCHEMA_DEPTH: usize = 32;

/// The schema accepting any value.
static ANY_SCHEMA: Value = Value::Bool(true);

/// A tool's parameters schema, which local `$ref`s resolve against.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SchemaRoot<'a> {
    schema: &'a Value,
}

/// Reference targets expanded while collecting one value's options.
struct Expansion<'a, 'b> {
    options: Vec<SchemaOption<'a>>,
    work_left: &'b mut usize,
    expanded: HashSet<*const Value>,
    /// Whether a reference was skipped because its target already expanded.
    skipped: bool,
}

impl<'a> Expansion<'a, '_> {
    fn charge(&mut self, work: usize) -> Option<()> {
        *self.work_left = self.work_left.checked_sub(work)?;
        Some(())
    }

    fn push(&mut self, option: SchemaOption<'a>) -> Option<()> {
        self.charge(1)?;
        self.options.push(option);
        Some(())
    }

    fn extend(&mut self, options: impl ExactSizeIterator<Item = SchemaOption<'a>>) -> Option<()> {
        self.charge(options.len())?;
        self.options.extend(options);
        Some(())
    }
}

/// Roots are equal when they are the same schema, which a pointer compare
/// decides without walking it.
impl PartialEq for SchemaRoot<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.schema, other.schema)
    }
}

impl Eq for SchemaRoot<'_> {}

/// One option of a value: a single JSON type under a narrowed schema, a
/// constant, or any value of the type.
#[derive(Debug, Clone)]
pub(crate) struct SchemaOption<'a> {
    pub(crate) ty: JsonType,
    pub(crate) source: OptionSource<'a>,
}

/// Where a [`SchemaOption`] comes from.
#[derive(Debug, Clone)]
pub(crate) enum OptionSource<'a> {
    /// A schema, of which the option takes the values of its type; [`narrow`]
    /// sets that type on it.
    Schema(&'a Map<String, Value>),
    /// A `const` or `enum` value.
    Literal(&'a Value),
    /// Any value of the option's type.
    Any,
}

/// An object schema's keys: its declared properties and how it treats the
/// keys it does not declare.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ObjectSchema<'a> {
    properties: Option<&'a Map<String, Value>>,
    pub(crate) required: &'a [Value],
    /// How undeclared keys are treated.
    pub(crate) additional: AdditionalProperties<'a>,
}

/// How an object schema treats the keys it does not declare.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum AdditionalProperties<'a> {
    /// No undeclared key is allowed.
    Forbidden,
    /// Undeclared keys take any value.
    #[default]
    Any,
    /// Undeclared keys take values under this schema.
    Schema(&'a Value),
}

/// JSON Schema type of a value option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonType {
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

impl<'a> SchemaRoot<'a> {
    pub(crate) fn new(schema: &'a Value) -> Self {
        Self { schema }
    }

    /// The parameters schema itself.
    pub(crate) fn schema(&self) -> &'a Value {
        self.schema
    }

    /// The parameters schema after following `$ref`s and single-schema
    /// `allOf`s.
    pub(crate) fn resolved(&self) -> &'a Value {
        self.resolve(self.schema)
    }

    /// The keys of the parameters schema, see [`ObjectSchema::of`].
    pub(crate) fn object(&self) -> ObjectSchema<'a> {
        ObjectSchema::of(self.resolved())
    }

    /// Follow `$ref`s and single-schema `allOf`s. A reference that does not
    /// resolve, or a chain deeper than [`MAX_SCHEMA_DEPTH`], accepts any value.
    fn resolve(&self, schema: &'a Value) -> &'a Value {
        let mut schema = schema;
        for _ in 0..=MAX_SCHEMA_DEPTH {
            if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
                match self.resolve_ref(reference) {
                    Some(target) => schema = target,
                    None => return &ANY_SCHEMA,
                }
                continue;
            }
            match schema.get("allOf").and_then(Value::as_array).map(Vec::as_slice) {
                Some([inner]) => schema = inner,
                _ => return schema,
            }
        }
        &ANY_SCHEMA
    }

    /// Every option of a value under `schema`.
    ///
    /// `const` and `enum` values become literal options, and `anyOf`, `oneOf`,
    /// and type arrays one option per alternative, in schema order. An object
    /// or array schema without `type` is typed by its `properties`,
    /// `additionalProperties`, or `items`. `"nullable": true`, the OpenAPI
    /// spelling of an optional value, adds a `null` option. Type names accept
    /// the aliases that real tool schemas use, such as `int` or `dict`.
    ///
    /// Each reference target expands at most once. A union gains no values
    /// from a repeated alternative, and a definition shared by several
    /// alternatives would otherwise expand once per path to it, exponentially
    /// in the nesting. A schema that constrains nothing, or whose references
    /// only lead back into it, yields [`Self::any`].
    pub(crate) fn options(&self, schema: &'a Value) -> Vec<SchemaOption<'a>> {
        let mut work_left = usize::MAX;
        self.options_with_budget(schema, &mut work_left)
            .expect("in-memory schema expansion cannot exhaust usize::MAX work")
    }

    /// Collect options, charging for each visited schema and emitted option.
    pub(crate) fn options_with_budget(
        &self,
        schema: &'a Value,
        work_left: &mut usize,
    ) -> Option<Vec<SchemaOption<'a>>> {
        let mut expansion = Expansion {
            options: Vec::new(),
            work_left,
            expanded: HashSet::new(),
            skipped: false,
        };
        self.options_at(schema, 0, &mut expansion)?;
        if expansion.options.is_empty() && expansion.skipped {
            expansion.extend(Self::any())?;
        }
        let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true);
        if nullable && !expansion.options.iter().any(|option| option.ty == JsonType::Null) {
            expansion.push(SchemaOption {
                ty: JsonType::Null,
                source: OptionSource::Any,
            })?;
        }
        Some(expansion.options)
    }

    /// One option per JSON value type, each accepting any value of the type.
    fn any() -> impl ExactSizeIterator<Item = SchemaOption<'a>> {
        JsonType::VALUE_TYPES.into_iter().map(|ty| SchemaOption {
            ty,
            source: OptionSource::Any,
        })
    }

    fn resolve_ref(&self, reference: &str) -> Option<&'a Value> {
        self.schema.pointer(reference.strip_prefix('#')?)
    }

    fn options_at(
        &self,
        schema: &'a Value,
        depth: usize,
        expansion: &mut Expansion<'a, '_>,
    ) -> Option<()> {
        expansion.charge(1)?;
        let schema = match schema {
            _ if depth > MAX_SCHEMA_DEPTH => return expansion.extend(Self::any()),
            Value::Bool(false) => return Some(()),
            Value::Object(schema) => schema,
            _ => return expansion.extend(Self::any()),
        };
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            let Some(target) = self.resolve_ref(reference) else {
                return expansion.extend(Self::any());
            };
            if !expansion.expanded.insert(std::ptr::from_ref(target)) {
                expansion.skipped = true;
                return Some(());
            }
            return self.options_at(target, depth + 1, expansion);
        }
        if let Some(value) = schema.get("const") {
            return expansion.push(SchemaOption::literal(value));
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return expansion.extend(values.iter().map(SchemaOption::literal));
        }
        if let Some(options) =
            schema.get("anyOf").or_else(|| schema.get("oneOf")).and_then(Value::as_array)
        {
            for option in options {
                self.options_at(option, depth + 1, expansion)?;
            }
            return Some(());
        }
        if let Some(schemas) = schema.get("allOf").and_then(Value::as_array) {
            return match schemas.as_slice() {
                [schema] => self.options_at(schema, depth + 1, expansion),
                _ => expansion.extend(Self::any()),
            };
        }
        match schema.get("type") {
            Some(Value::String(name)) => expansion.extend(
                JsonType::parse(name).map(|ty| SchemaOption::typed(schema, ty)).into_iter(),
            ),
            Some(Value::Array(names)) => {
                for name in names {
                    expansion.charge(1)?;
                    if let Some(ty) = name.as_str().and_then(JsonType::parse) {
                        expansion.push(SchemaOption::typed(schema, ty))?;
                    }
                }
                Some(())
            }
            Some(_) => expansion.extend(Self::any()),
            None if schema.contains_key("properties")
                || schema.contains_key("additionalProperties") =>
            {
                expansion.push(SchemaOption::typed(schema, JsonType::Object))
            }
            None if schema.contains_key("items") => {
                expansion.push(SchemaOption::typed(schema, JsonType::Array))
            }
            None => expansion.extend(Self::any()),
        }
    }
}

impl<'a> ObjectSchema<'a> {
    /// The keys of an already resolved `schema`: an object schema's own, none
    /// for `false`, and any key with any value for any other schema.
    fn of(schema: &'a Value) -> Self {
        match schema {
            Value::Object(schema) => Self::new(schema),
            Value::Bool(false) => Self {
                additional: AdditionalProperties::Forbidden,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    /// The keys of an object schema.
    pub(crate) fn new(schema: &'a Map<String, Value>) -> Self {
        let properties = schema.get("properties").and_then(Value::as_object);
        let additional = match schema.get("additionalProperties") {
            Some(Value::Bool(false)) => AdditionalProperties::Forbidden,
            Some(schema @ Value::Object(_)) => AdditionalProperties::Schema(schema),
            Some(_) => AdditionalProperties::Any,
            // Strict schemas allow no undeclared properties, and a schema
            // without declared properties allows any.
            None if schema.contains_key("properties") => AdditionalProperties::Forbidden,
            None => AdditionalProperties::Any,
        };
        Self {
            properties,
            required: schema.get("required").and_then(Value::as_array).map_or(&[], Vec::as_slice),
            additional,
        }
    }

    /// The declared properties and their schemas, in declared order.
    pub(crate) fn properties(&self) -> impl Iterator<Item = (&'a String, &'a Value)> {
        self.properties.into_iter().flatten()
    }

    /// Whether `key` is required.
    pub(crate) fn is_required(&self, key: &str) -> bool {
        self.required.iter().any(|required| required.as_str() == Some(key))
    }

    /// The schema of the value at `key`: its declared schema, else the schema
    /// undeclared keys take. `None` when the key is undeclared and undeclared
    /// keys take no schema of their own, being forbidden or taking any value.
    pub(crate) fn property(&self, key: &str) -> Option<&'a Value> {
        match self.properties.and_then(|properties| properties.get(key)) {
            Some(schema) => Some(schema),
            None => match self.additional {
                AdditionalProperties::Schema(schema) => Some(schema),
                AdditionalProperties::Forbidden | AdditionalProperties::Any => None,
            },
        }
    }
}

impl<'a> SchemaOption<'a> {
    /// The schema of a [`OptionSource::Schema`] option.
    pub(crate) fn schema(&self) -> Option<&'a Map<String, Value>> {
        match self.source {
            OptionSource::Schema(schema) => Some(schema),
            OptionSource::Literal(_) | OptionSource::Any => None,
        }
    }

    /// The option of `schema` that takes its values of type `ty`.
    fn typed(schema: &'a Map<String, Value>, ty: JsonType) -> Self {
        Self {
            ty,
            source: OptionSource::Schema(schema),
        }
    }

    fn literal(value: &'a Value) -> Self {
        Self {
            ty: JsonType::of_value(value),
            source: OptionSource::Literal(value),
        }
    }
}

/// `schema` with its `type` set to the canonical name of `ty`, copied only
/// when that changes it.
pub(crate) fn narrow(schema: &Map<String, Value>, ty: JsonType) -> Cow<'_, Map<String, Value>> {
    if schema.get("type").and_then(Value::as_str) == Some(ty.name()) {
        Cow::Borrowed(schema)
    } else {
        let mut schema = schema.clone();
        schema.insert("type".to_string(), Value::String(ty.name().to_string()));
        Cow::Owned(schema)
    }
}

impl JsonType {
    /// The types of JSON values, which do not distinguish integers.
    const VALUE_TYPES: [Self; 6] = [
        Self::String,
        Self::Number,
        Self::Boolean,
        Self::Null,
        Self::Object,
        Self::Array,
    ];

    /// The JSON Schema type name.
    pub fn name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Integer => "integer",
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::Null => "null",
            Self::Object => "object",
            Self::Array => "array",
        }
    }

    /// Schema accepting every JSON value of this type.
    pub(crate) fn any_schema(self) -> Value {
        match self {
            Self::Object => json!({ "type": "object", "additionalProperties": true }),
            Self::Array => json!({ "type": "array", "items": true }),
            ty => json!({ "type": ty.name() }),
        }
    }

    /// Parse a schema type name, including aliases used by real tool schemas.
    fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        Some(match name.as_str() {
            "string" | "str" | "text" | "varchar" | "char" | "enum" => Self::String,
            "integer" | "int" => Self::Integer,
            "number" | "float" | "double" => Self::Number,
            "boolean" | "bool" | "binary" => Self::Boolean,
            "object" | "dict" | "map" => Self::Object,
            "array" | "arr" | "list" | "sequence" => Self::Array,
            "null" => Self::Null,
            _ if name.starts_with("int")
                || name.starts_with("uint")
                || name.starts_with("long")
                || name.starts_with("short")
                || name.starts_with("unsigned") =>
            {
                Self::Integer
            }
            _ if name.starts_with("num") || name.starts_with("float") => Self::Number,
            _ if name.starts_with("dict") => Self::Object,
            _ if name.starts_with("list") => Self::Array,
            _ => return None,
        })
    }

    pub(crate) fn of_value(value: &Value) -> Self {
        match value {
            Value::String(_) => Self::String,
            Value::Number(number) if number.is_f64() => Self::Number,
            Value::Number(_) => Self::Integer,
            Value::Bool(_) => Self::Boolean,
            Value::Null => Self::Null,
            Value::Object(_) => Self::Object,
            Value::Array(_) => Self::Array,
        }
    }
}

#[cfg(test)]
mod tests {
    use expect_test::{Expect, expect};
    use serde_json::json;

    use super::*;

    /// A Pydantic v2 `model_json_schema()` for a nested model, an enum, and an
    /// optional nested model.
    fn pydantic_schema() -> Value {
        json!({
            "$defs": {
                "Place": {
                    "properties": { "city": { "title": "City", "type": "string" } },
                    "required": ["city"],
                    "title": "Place",
                    "type": "object"
                },
                "Unit": { "enum": ["celsius", "fahrenheit"], "title": "Unit", "type": "string" }
            },
            "properties": {
                "place": { "$ref": "#/$defs/Place" },
                "unit": { "$ref": "#/$defs/Unit", "default": "celsius" },
                "backup": { "anyOf": [{ "$ref": "#/$defs/Place" }, { "type": "null" }], "default": null }
            },
            "required": ["place"],
            "title": "Args",
            "type": "object"
        })
    }

    fn check_options(root: &Value, schema: &Value, expected: Expect) {
        let options = SchemaRoot::new(root)
            .options(schema)
            .into_iter()
            .map(|option| match option.source {
                OptionSource::Schema(schema) => format!(
                    "{} {}",
                    option.ty.name(),
                    Value::Object(narrow(schema, option.ty).into_owned())
                ),
                OptionSource::Literal(value) => format!("{} = {value}", option.ty.name()),
                OptionSource::Any => format!("{} any", option.ty.name()),
            })
            .collect::<Vec<_>>();
        expected.assert_debug_eq(&options);
    }

    /// Render the keys of the parameters schema `root` and the schema its
    /// undeclared key `other` takes.
    fn check_object(root: Value, expected: Expect) {
        let object = SchemaRoot::new(&root).object();
        let declared = object
            .properties()
            .map(|(key, schema)| {
                let required = if object.is_required(key) {
                    " required"
                } else {
                    ""
                };
                format!("{key}{required}: {schema}")
            })
            .collect::<Vec<_>>();
        let additional = match object.additional {
            AdditionalProperties::Forbidden => "forbidden".to_string(),
            AdditionalProperties::Any => "any".to_string(),
            AdditionalProperties::Schema(schema) => format!("schema {schema}"),
        };
        let other = object.property("other").map(Value::to_string);
        expected.assert_eq(&format!(
            "declared: {declared:?}\nadditional: {additional}\nother: {other:?}\n"
        ));
    }

    #[test]
    fn object_keys_classify_undeclared_ones() {
        // Without `additionalProperties`, declared properties close the object.
        check_object(
            json!({
                "type": "object",
                "properties": { "city": { "type": "string" }, "days": { "type": "integer" } },
                "required": ["city"]
            }),
            expect![[r#"
                declared: ["city required: {\"type\":\"string\"}", "days: {\"type\":\"integer\"}"]
                additional: forbidden
                other: None
            "#]],
        );
        check_object(
            json!({ "type": "object" }),
            expect![[r#"
            declared: []
            additional: any
            other: None
        "#]],
        );
        check_object(
            json!({ "type": "object", "properties": {}, "additionalProperties": true }),
            expect![[r#"
                declared: []
                additional: any
                other: None
            "#]],
        );
        check_object(
            json!({ "type": "object", "additionalProperties": false }),
            expect![[r#"
                declared: []
                additional: forbidden
                other: None
            "#]],
        );
        // Declared properties keep their own schema over the additional one.
        check_object(
            json!({
                "type": "object",
                "properties": { "other": {} },
                "additionalProperties": { "type": "integer" }
            }),
            expect![[r#"
                declared: ["other: {}"]
                additional: schema {"type":"integer"}
                other: Some("{}")
            "#]],
        );
        check_object(
            json!(false),
            expect![[r#"
            declared: []
            additional: forbidden
            other: None
        "#]],
        );
        check_object(
            json!(true),
            expect![[r#"
            declared: []
            additional: any
            other: None
        "#]],
        );
    }

    #[test]
    fn object_keys_follow_a_root_reference() {
        // The additional schema is returned as written; its own reference
        // resolves when its options are read.
        check_object(
            json!({
                "$ref": "#/$defs/counts",
                "$defs": {
                    "counts": {
                        "type": "object",
                        "additionalProperties": { "$ref": "#/$defs/count" }
                    },
                    "count": { "type": "integer" }
                }
            }),
            expect![[r##"
                declared: []
                additional: schema {"$ref":"#/$defs/count"}
                other: Some("{\"$ref\":\"#/$defs/count\"}")
            "##]],
        );
    }

    #[test]
    fn references_resolve_to_their_definitions() {
        let root = pydantic_schema();
        let properties = &root["properties"];
        check_options(
            &root,
            &properties["place"],
            expect![[r#"
            [
                "object {\"properties\":{\"city\":{\"title\":\"City\",\"type\":\"string\"}},\"required\":[\"city\"],\"title\":\"Place\",\"type\":\"object\"}",
            ]
        "#]],
        );
        check_options(
            &root,
            &properties["unit"],
            expect![[r#"
            [
                "string = \"celsius\"",
                "string = \"fahrenheit\"",
            ]
        "#]],
        );
        check_options(
            &root,
            &properties["backup"],
            expect![[r#"
            [
                "object {\"properties\":{\"city\":{\"title\":\"City\",\"type\":\"string\"}},\"required\":[\"city\"],\"title\":\"Place\",\"type\":\"object\"}",
                "null {\"type\":\"null\"}",
            ]
        "#]],
        );
    }

    #[test]
    fn unresolvable_and_cyclic_references_accept_any_value() {
        let root = json!({
            "$defs": { "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" } },
            "properties": {
                "missing": { "$ref": "#/$defs/missing" },
                "cycle": { "$ref": "#/$defs/a" },
                "remote": { "$ref": "https://example.com/schema.json" }
            }
        });
        let schema_root = SchemaRoot::new(&root);
        for key in ["missing", "cycle", "remote"] {
            assert_eq!(
                schema_root.resolve(&root["properties"][key]),
                &ANY_SCHEMA,
                "{key}"
            );
            assert!(
                schema_root
                    .options(&root["properties"][key])
                    .iter()
                    .all(|option| matches!(option.source, OptionSource::Any)),
                "{key}"
            );
        }
    }

    #[test]
    fn options_normalize_common_schema_spellings() {
        let root = json!({});
        check_options(
            &root,
            &json!({ "type": ["int", "null"], "minimum": 0 }),
            expect![[r#"
                [
                    "integer {\"type\":\"integer\",\"minimum\":0}",
                    "null {\"type\":\"null\",\"minimum\":0}",
                ]
            "#]],
        );
        check_options(
            &root,
            &json!({ "type": "string", "nullable": true }),
            expect![[r#"
                [
                    "string {\"type\":\"string\",\"nullable\":true}",
                    "null any",
                ]
            "#]],
        );
        check_options(
            &root,
            &json!({ "enum": ["a", 1, 1.5, null] }),
            expect![[r#"
                [
                    "string = \"a\"",
                    "integer = 1",
                    "number = 1.5",
                    "null = null",
                ]
            "#]],
        );
        check_options(
            &root,
            &json!({ "allOf": [{ "type": "boolean" }] }),
            expect![[r#"
                [
                    "boolean {\"type\":\"boolean\"}",
                ]
            "#]],
        );
        check_options(
            &root,
            &json!({ "items": { "type": "string" } }),
            expect![[r#"
                [
                    "array {\"items\":{\"type\":\"string\"},\"type\":\"array\"}",
                ]
            "#]],
        );
    }
}
