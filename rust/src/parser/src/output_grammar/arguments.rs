// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool-call argument grammars for keyed-parameter protocols.
//!
//! Many tool-call protocols render the root arguments object as a sequence of
//! keyed parameters. [`arguments`] owns what follows from the JSON schema
//! alone: which parameters exist, their order and presence, and every option
//! a parameter value can take, with `$ref`s resolved and unions, type arrays,
//! and enums split per option. An [`ArgumentSyntax`], implemented next to each
//! parser, decides how one parameter and its value options are rendered.
//! Values nested below a parameter stay with XGrammar's JSON schema converter
//! through [`ValueOption::json`].
//!
//! This is for protocols whose argument rendering XGrammar's per-model schema
//! styles do not cover, or cover without matching the parser. Parameter lists
//! follow those styles' fixed-order property semantics, with these deliberate
//! differences:
//!
//! - Unions, type arrays, and mixed enums split into one option per
//!   alternative, so a syntax can keep a value's type label consistent with
//!   the value.
//! - Additional-property keys are not required to differ from declared keys.
//! - String `format` and length constraints are not enforced. `pattern` is.
//! - `minProperties` and `maxProperties` are not enforced.
//! - `allOf` with more than one schema accepts any value.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};
use xgrammar_structural_tag::format::{EndBoundary, Format, JsonSchemaFormat, TokenFormat};

pub use crate::schema::JsonType;
use crate::schema::{self, OptionSource, SchemaOption, SchemaRoot};

/// The schema accepting any value.
static ANY_SCHEMA: Value = Value::Bool(true);

/// The definition under which an embedded schema carries the whole parameters
/// schema, see [`ArgumentContext::json`].
const PARAMETERS_DEFINITION: &str = "__parameters";

/// How one protocol renders the parameters of a call.
pub trait ArgumentSyntax {
    /// Text around and between parameters, or `None` when parameters are
    /// adjacent.
    fn separator(&self) -> Option<Format>;

    /// The grammar of one parameter whose value takes one of `options`, or
    /// `None` when none of them can be rendered.
    fn parameter(&self, key: ParameterKey<'_>, options: &[ValueOption<'_>]) -> Option<Format>;
}

/// The key of one parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterKey<'a> {
    /// A property declared by the schema.
    Declared(&'a str),
    /// Any key allowed by `additionalProperties` or an unconstrained schema.
    Free,
}

impl ParameterKey<'_> {
    /// Pattern of free keys, as in XGrammar's XML styles.
    pub const FREE_PATTERN: &'static str = "[a-zA-Z_][a-zA-Z0-9_]*";

    /// `prefix KEY suffix content end`: a tag for a declared key, or a
    /// sequence matching [`Self::FREE_PATTERN`] for a free key.
    pub fn tag(
        &self,
        prefix: &str,
        suffix: &str,
        content: Format,
        end: impl Into<EndBoundary>,
    ) -> Format {
        match self {
            Self::Declared(key) => Format::tag(format!("{prefix}{key}{suffix}"), content, end),
            Self::Free => Format::sequence(vec![
                Format::const_string(prefix),
                Format::regex(Self::FREE_PATTERN),
                Format::const_string(suffix),
                content,
                match end.into() {
                    EndBoundary::Text(end) => Format::const_string(end),
                    EndBoundary::Texts(ends) => {
                        one_of(ends.into_iter().map(Format::const_string).collect())
                    }
                    EndBoundary::Token(end) => Format::Token(TokenFormat { token: end.token }),
                },
            ]),
        }
    }
}

/// One option of a parameter value: a single JSON type under a narrowed
/// schema, a constant, or any value of the type.
pub struct ValueOption<'a> {
    /// The option's JSON Schema type.
    pub ty: JsonType,
    source: OptionSource<'a>,
    cx: &'a ArgumentContext<'a>,
}

impl ValueOption<'_> {
    /// The option as JSON text.
    pub fn json(&self) -> Format {
        match &self.source {
            OptionSource::Schema(schema) => {
                self.cx.json(Value::Object(schema::narrow(schema, self.ty).into_owned()))
            }
            OptionSource::Literal(value) => self.cx.json(json!({ "const": value })),
            OptionSource::Any => self.cx.json(self.ty.any_schema()),
        }
    }

    /// The option as raw text that ends before any of `terminators`, or `None`
    /// for a non-string option or a constant containing a terminator or an
    /// excluded substring.
    pub fn raw_string(&self, terminators: &[&str]) -> Option<Format> {
        if self.ty != JsonType::String {
            return None;
        }
        let excludes = self
            .cx
            .options
            .excludes
            .iter()
            .map(String::as_str)
            .chain(terminators.iter().copied())
            .collect::<Vec<_>>();
        let text = || Format::any_text_excluding(&excludes);
        Some(match &self.source {
            OptionSource::Literal(Value::String(value)) => {
                if excludes.iter().any(|exclude| value.contains(exclude)) {
                    return None;
                }
                Format::const_string(value)
            }
            OptionSource::Literal(_) => unreachable!("literal options are typed by their value"),
            OptionSource::Schema(schema) => match schema.get("pattern").and_then(Value::as_str) {
                Some(pattern) => Format::regex(pattern),
                None => text(),
            },
            OptionSource::Any => text(),
        })
    }
}

/// Request options that also apply to nested JSON schema regions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArgumentOptions {
    /// Whether object properties may appear in any order, at the parameter
    /// level and in nested objects.
    pub any_order: bool,
    /// Maximum consecutive whitespace characters, or no limit when unset.
    pub max_whitespace_cnt: Option<i32>,
    /// Substrings forbidden in string values, nested JSON strings included.
    pub excludes: Vec<String>,
}

/// Request state shared by the value options of one call.
struct ArgumentContext<'a> {
    options: &'a ArgumentOptions,
    root: SchemaRoot<'a>,
    /// The parameters schema as a definition of embedded regions, when it has
    /// references into its property tree or to itself.
    embedded_parameters: Option<EmbeddedParameters>,
}

/// The parameters schema as a definition of embedded regions.
struct EmbeddedParameters {
    /// The parameters schema with its JSON-pointer `$ref`s rebased under
    /// [`PARAMETERS_DEFINITION`].
    schema: Value,
    /// The JSON-pointer `$ref`s in each root definition, keyed by the
    /// definition's pointer (`#/$defs/NAME`), before rebasing.
    definition_refs: HashMap<String, Vec<String>>,
}

impl EmbeddedParameters {
    /// `None` when every JSON-pointer `$ref` of `schema` points into the root
    /// `$defs` or `definitions`, which embedded regions keep anyway, or when a
    /// subschema is its own resource (`$id`): its pointers resolve against it,
    /// which relocation cannot preserve once option expansion unwraps it.
    fn new(schema: &Value) -> Option<Self> {
        let mut schema = schema.clone();
        if has_nested_resource(&mut schema) || !leaves_definitions(&mut schema) {
            return None;
        }
        let mut definition_refs = HashMap::new();
        for key in ["$defs", "definitions"] {
            let Some(definitions) = schema.get_mut(key).and_then(Value::as_object_mut) else {
                continue;
            };
            for (name, definition) in definitions {
                let pointer = format!("#/{key}/{}", name.replace('~', "~0").replace('/', "~1"));
                definition_refs.insert(pointer, pointer_refs(definition));
            }
        }
        for_each_ref(&mut schema, &mut rebase);
        Some(Self {
            schema,
            definition_refs,
        })
    }

    /// Whether `region` needs the whole parameters schema to resolve its
    /// references once embedded on its own: a pointer reachable from it,
    /// directly or through the root definitions it uses, leaves them. A
    /// pointer into part of a definition counts as using all of it.
    fn needed_by(&self, region: &mut Value) -> bool {
        let mut pending = pointer_refs(region);
        let mut used = HashSet::new();
        while let Some(reference) = pending.pop() {
            let Some(definition) = definition_of(&reference) else {
                return true;
            };
            if used.insert(definition.to_string())
                && let Some(refs) = self.definition_refs.get(definition)
            {
                pending.extend(refs.iter().cloned());
            }
        }
        false
    }
}

impl ArgumentContext<'_> {
    /// A JSON value under `schema`, a region of the parameters schema, with
    /// its local `$ref`s kept resolvable once embedded on its own.
    ///
    /// The region keeps the root's definitions. When its references reach
    /// into the parameters' property tree (`#/properties/...`) or to the
    /// parameters themselves (`#`), the region instead carries the whole
    /// parameters schema as a definition, and its JSON-pointer references are
    /// rebased onto it.
    fn json(&self, mut schema: Value) -> Format {
        let embedded = self
            .embedded_parameters
            .as_ref()
            .filter(|parameters| parameters.needed_by(&mut schema));
        if let Some(parameters) = embedded {
            for_each_ref(&mut schema, &mut rebase);
            if let Some(schema) = schema.as_object_mut() {
                let definitions = schema.entry("$defs").or_insert_with(|| json!({}));
                if let Some(definitions) = definitions.as_object_mut() {
                    definitions
                        .insert(PARAMETERS_DEFINITION.to_string(), parameters.schema.clone());
                }
            }
        } else if let (Some(schema), Some(root)) =
            (schema.as_object_mut(), self.root.schema().as_object())
        {
            for key in ["$defs", "definitions"] {
                if let Some(definitions) = root.get(key) {
                    schema.entry(key).or_insert_with(|| definitions.clone());
                }
            }
        }
        Format::JsonSchema(JsonSchemaFormat {
            excludes: self.options.excludes.clone(),
            ..JsonSchemaFormat::new(schema)
                .with_any_order(self.options.any_order)
                .with_max_whitespace_cnt(self.options.max_whitespace_cnt)
        })
    }

    /// Every option of a value under `schema`.
    fn value_options<'s>(&'s self, schema: &'s Value) -> Vec<ValueOption<'s>> {
        let root: SchemaRoot<'s> = self.root;
        root.options(schema)
            .into_iter()
            .map(|SchemaOption { ty, source }| ValueOption {
                ty,
                source,
                cx: self,
            })
            .collect()
    }
}

/// Build the grammar of one call's arguments under `schema`, the tool's
/// parameters schema, rendering each parameter with `syntax`.
pub fn arguments(schema: &Value, syntax: &dyn ArgumentSyntax, options: &ArgumentOptions) -> Format {
    parameter_list(
        options,
        syntax.separator(),
        parameters(schema, syntax, options),
    )
}

/// The parameters of one call, each rendered by an [`ArgumentSyntax`], for a
/// syntax that lists them itself rather than through [`arguments`].
pub struct Parameters {
    /// The declared parameters, in declared order.
    pub declared: Vec<Parameter>,
    /// Any one additional parameter, if the schema allows them.
    pub additional: Option<Format>,
}

/// One declared parameter.
pub struct Parameter {
    pub key: String,
    pub format: Format,
    pub required: bool,
}

/// The parameters of one call under `schema`, the tool's parameters schema,
/// rendering each parameter with `syntax`.
pub fn parameters(
    schema: &Value,
    syntax: &dyn ArgumentSyntax,
    options: &ArgumentOptions,
) -> Parameters {
    let cx = ArgumentContext {
        options,
        root: SchemaRoot::new(schema),
        embedded_parameters: EmbeddedParameters::new(schema),
    };
    let parameter =
        |key: ParameterKey<'_>, schema: &Value| syntax.parameter(key, &cx.value_options(schema));

    match cx.root.resolved() {
        Value::Object(schema) => {
            let additional = match schema.get("additionalProperties") {
                Some(Value::Bool(false)) => None,
                Some(additional) => parameter(ParameterKey::Free, additional),
                // Strict schemas allow no undeclared properties, and a schema
                // without declared properties allows any.
                None if schema.contains_key("properties") => None,
                None => parameter(ParameterKey::Free, &ANY_SCHEMA),
            };
            let required = schema
                .get("required")
                .and_then(Value::as_array)
                .map(|required| required.iter().filter_map(Value::as_str).collect::<Vec<_>>())
                .unwrap_or_default();
            let declared = schema
                .get("properties")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .filter_map(|(key, schema)| {
                    Some(Parameter {
                        key: key.clone(),
                        format: parameter(ParameterKey::Declared(key), schema)?,
                        required: required.contains(&key.as_str()),
                    })
                })
                .collect();
            Parameters {
                declared,
                additional,
            }
        }
        Value::Bool(false) => Parameters {
            declared: vec![],
            additional: None,
        },
        _ => Parameters {
            declared: vec![],
            additional: parameter(ParameterKey::Free, &ANY_SCHEMA),
        },
    }
}

/// Whether `reference` is a JSON pointer (`#` or `#/...`) rather than an
/// anchor (`#name`) or an external reference.
fn is_pointer(reference: &str) -> bool {
    reference == "#" || reference.starts_with("#/")
}

/// The root definition `reference` points into (`#/$defs/NAME`), or `None`
/// when it points elsewhere.
fn definition_of(reference: &str) -> Option<&str> {
    ["#/$defs/", "#/definitions/"].into_iter().find_map(|prefix| {
        let name = reference.strip_prefix(prefix)?;
        Some(&reference[..prefix.len() + name.find('/').unwrap_or(name.len())])
    })
}

/// The JSON-pointer `$ref`s in `schema`.
fn pointer_refs(schema: &mut Value) -> Vec<String> {
    let mut refs = Vec::new();
    for_each_ref(schema, &mut |reference| {
        if is_pointer(reference) {
            refs.push(reference.clone());
        }
    });
    refs
}

/// Whether a JSON-pointer `$ref` in `schema` points outside the root `$defs`
/// and `definitions`.
fn leaves_definitions(schema: &mut Value) -> bool {
    pointer_refs(schema).iter().any(|reference| definition_of(reference).is_none())
}

/// Whether a subschema below the root of `schema` declares its own resource
/// (`$id`).
fn has_nested_resource(schema: &mut Value) -> bool {
    let mut resources = 0;
    for_each_schema(schema, &mut |schema| {
        resources += usize::from(schema.contains_key("$id"));
    });
    resources > usize::from(schema.get("$id").is_some())
}

/// Rebase `reference` under [`PARAMETERS_DEFINITION`] if it is a JSON pointer.
fn rebase(reference: &mut String) {
    if is_pointer(reference) {
        reference.replace_range(..1, &format!("#/$defs/{PARAMETERS_DEFINITION}"));
    }
}

/// Call `f` on every schema `$ref` in `schema`.
fn for_each_ref(schema: &mut Value, f: &mut impl FnMut(&mut String)) {
    for_each_schema(schema, &mut |schema| {
        if let Some(Value::String(reference)) = schema.get_mut("$ref") {
            f(reference);
        }
    });
}

/// Call `f` on `schema` and every subschema in it, skipping instance data
/// (`const`, `enum`, `default`, `examples`) and the keys of subschema maps.
/// One mutable walk serves both rebasing and the checks that decide on it.
fn for_each_schema(schema: &mut Value, f: &mut impl FnMut(&mut Map<String, Value>)) {
    match schema {
        Value::Array(schemas) => schemas.iter_mut().for_each(|schema| for_each_schema(schema, f)),
        Value::Object(schema) => {
            f(schema);
            for (keyword, value) in schema.iter_mut() {
                match (keyword.as_str(), value) {
                    ("const" | "enum" | "default" | "examples", _) => {}
                    (
                        "properties" | "patternProperties" | "$defs" | "definitions"
                        | "dependentSchemas",
                        Value::Object(schemas),
                    ) => schemas.values_mut().for_each(|schema| for_each_schema(schema, f)),
                    (_, value) => for_each_schema(value, f),
                }
            }
        }
        _ => {}
    }
}

/// Parameters in declared order, required ones mandatory, followed by any
/// number of additional parameters; or, under `any_order`, any sequence of
/// them with at least one when some are required.
fn parameter_list(
    options: &ArgumentOptions,
    separator: Option<Format>,
    Parameters {
        declared,
        additional,
    }: Parameters,
) -> Format {
    let separated = |parameter: Format| match &separator {
        Some(separator) => Format::sequence(vec![parameter, separator.clone()]),
        None => parameter,
    };
    let mut elements = Vec::from_iter(separator.clone());
    if options.any_order {
        let any_required = declared.iter().any(|parameter| parameter.required);
        let parameters = declared
            .into_iter()
            .map(|parameter| parameter.format)
            .chain(additional)
            .collect::<Vec<_>>();
        if !parameters.is_empty() {
            let parameter = separated(one_of(parameters));
            elements.push(if any_required {
                Format::plus(parameter)
            } else {
                Format::star(parameter)
            });
        }
    } else {
        for Parameter {
            format, required, ..
        } in declared
        {
            let parameter = separated(format);
            elements.push(if required {
                parameter
            } else {
                Format::optional(parameter)
            });
        }
        if let Some(additional) = additional {
            elements.push(Format::star(separated(additional)));
        }
    }
    match elements.len() {
        0 => Format::const_string(""),
        1 => elements.pop().expect("one element"),
        _ => Format::sequence(elements),
    }
}

/// One of `formats`, without an `or` around a single format.
pub fn one_of(mut formats: Vec<Format>) -> Format {
    if formats.len() == 1 {
        formats.pop().expect("one format")
    } else {
        Format::or(formats)
    }
}

/// `options` grouped by `key`, in order of first appearance.
pub fn group_by<'o, 'a, K: PartialEq>(
    options: &'o [ValueOption<'a>],
    key: impl Fn(&ValueOption<'a>) -> K,
) -> Vec<(K, Vec<&'o ValueOption<'a>>)> {
    let mut groups: Vec<(K, Vec<&ValueOption<'a>>)> = Vec::new();
    for option in options {
        let key = key(option);
        match groups.iter_mut().find(|(existing, _)| *existing == key) {
            Some((_, group)) => group.push(option),
            None => groups.push((key, vec![option])),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use super::*;
    use crate::output_grammar::test_utils::outline;
    use expect_test::{Expect, expect};
    use serde_json::json;

    /// Qwen-like: `<parameter=KEY>VALUE</parameter>` on separate lines, with
    /// raw strings.
    struct Untyped;

    impl ArgumentSyntax for Untyped {
        fn separator(&self) -> Option<Format> {
            Some(Format::const_string("\n"))
        }

        fn parameter(&self, key: ParameterKey<'_>, options: &[ValueOption<'_>]) -> Option<Format> {
            let values = options
                .iter()
                .filter_map(|option| match option.ty {
                    JsonType::String => option.raw_string(&["</parameter>"]),
                    _ => Some(option.json()),
                })
                .collect::<Vec<_>>();
            (!values.is_empty())
                .then(|| key.tag("<parameter=", ">", one_of(values), "</parameter>"))
        }
    }

    /// K3-like: `<arg key="KEY" type="TYPE">VALUE</arg>` with adjacent
    /// parameters and one header per JSON type.
    struct Typed;

    impl ArgumentSyntax for Typed {
        fn separator(&self) -> Option<Format> {
            None
        }

        fn parameter(&self, key: ParameterKey<'_>, options: &[ValueOption<'_>]) -> Option<Format> {
            let tags = group_by(options, |option| option.ty)
                .into_iter()
                .filter_map(|(ty, options)| {
                    let values = options
                        .into_iter()
                        .filter_map(|option| match ty {
                            JsonType::String => option.raw_string(&["</arg>"]),
                            _ => Some(option.json()),
                        })
                        .collect::<Vec<_>>();
                    (!values.is_empty()).then(|| {
                        let suffix = format!("\" type=\"{}\">", ty.name());
                        key.tag("<arg key=\"", &suffix, one_of(values), "</arg>")
                    })
                })
                .collect::<Vec<_>>();
            (!tags.is_empty()).then(|| one_of(tags))
        }
    }

    fn check(schema: Value, syntax: &dyn ArgumentSyntax, expected: Expect) {
        check_with(schema, syntax, &ArgumentOptions::default(), expected);
    }

    fn check_with(
        schema: Value,
        syntax: &dyn ArgumentSyntax,
        options: &ArgumentOptions,
        expected: Expect,
    ) {
        expected.assert_eq(&outline(&arguments(&schema, syntax, options)));
    }

    fn weather_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "location": { "type": "string" },
                "unit": { "enum": ["celsius", "fahrenheit"] },
                "days": { "type": "integer", "minimum": 1 }
            },
            "required": ["location"]
        })
    }

    #[test]
    fn parameters_follow_declared_order() {
        check(
            weather_schema(),
            &Untyped,
            expect![[r#"
                sequence
                  `\n`
                  sequence
                    tag `<parameter=location>` text excluding [`</parameter>`] `</parameter>`
                    `\n`
                  optional
                    sequence
                      tag `<parameter=unit>` .. `</parameter>`
                        or
                          `celsius`
                          `fahrenheit`
                      `\n`
                  optional
                    sequence
                      tag `<parameter=days>` json(integer(minimum=1)) `</parameter>`
                      `\n`
            "#]],
        );
    }

    #[test]
    fn any_order_repeats_any_declared_parameter() {
        check_with(
            weather_schema(),
            &Typed,
            &ArgumentOptions {
                any_order: true,
                ..Default::default()
            },
            expect![[r#"
                plus
                  or
                    tag `<arg key="location" type="string">` text excluding [`</arg>`] `</arg>`
                    tag `<arg key="unit" type="string">` .. `</arg>`
                      or
                        `celsius`
                        `fahrenheit`
                    tag `<arg key="days" type="integer">` json(integer(minimum=1)) any_order `</arg>`
            "#]],
        );
    }

    #[test]
    fn unions_and_mixed_enums_split_per_option() {
        check(
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": ["integer", "string", "null"] },
                    "mode": { "enum": ["fast", 1] },
                    "q": { "anyOf": [{ "type": "string", "pattern": "[a-z]+" }, { "type": "array", "items": { "type": "string" } }] }
                },
                "required": ["q"]
            }),
            &Typed,
            expect![[r#"
                sequence
                  optional
                    or
                      tag `<arg key="id" type="integer">` json(integer) `</arg>`
                      tag `<arg key="id" type="string">` text excluding [`</arg>`] `</arg>`
                      tag `<arg key="id" type="null">` json(null) `</arg>`
                  optional
                    or
                      tag `<arg key="mode" type="string">` `fast` `</arg>`
                      tag `<arg key="mode" type="integer">` json(1) `</arg>`
                  or
                    tag `<arg key="q" type="string">` /[a-z]+/ `</arg>`
                    tag `<arg key="q" type="array">` json(string[]) `</arg>`
            "#]],
        );
    }

    #[test]
    fn references_resolve_against_the_root_definitions() {
        let schema = json!({
            "$defs": {
                "place": { "type": "object", "properties": { "city": { "type": "string" } } },
                "name": { "type": "string" }
            },
            "type": "object",
            "properties": {
                "place": { "$ref": "#/$defs/place" },
                "name": { "$ref": "#/$defs/name" }
            },
            "required": ["place", "name"]
        });
        let arguments = arguments(&schema, &Typed, &ArgumentOptions::default());
        expect![[r#"
            sequence
              tag `<arg key="place" type="object">` json({ city?: string } where place = { city?: string }, name = string) `</arg>`
              tag `<arg key="name" type="string">` text excluding [`</arg>`] `</arg>`
        "#]].assert_eq(&outline(&arguments));

        // Nested JSON regions keep the definitions for their own references.
        let serialized = serde_json::to_value(&arguments).unwrap();
        assert_eq!(
            serialized["elements"][0]["content"]["json_schema"]["$defs"],
            schema["$defs"]
        );
    }

    #[test]
    fn references_into_the_property_tree_resolve_in_embedded_schemas() {
        // zod-to-json-schema's default `$refStrategy: "root"` points repeated
        // subschemas into the property tree, next to root definitions and
        // anchors.
        let schema = json!({
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {
                        "limit": { "$anchor": "limit", "type": "integer" },
                        "same": { "$ref": "#/properties/config/properties/limit" },
                        "tag": { "$ref": "#/$defs/tag" },
                        "alias": { "$ref": "#limit" },
                        "root": { "$ref": "#" }
                    },
                    "additionalProperties": false
                }
            },
            "required": ["config"],
            "$defs": { "tag": { "type": "string" } }
        });
        let config = embedded_schema(&schema);
        let resolve = |config: &Value, property: &str| {
            let reference = config["properties"][property]["$ref"].as_str().unwrap();
            config.pointer(reference.strip_prefix('#').unwrap()).cloned()
        };
        let limit = json!({ "$anchor": "limit", "type": "integer" });

        assert_eq!(resolve(&config, "same"), Some(limit.clone()));
        assert_eq!(resolve(&config, "tag"), Some(json!({ "type": "string" })));
        // Anchors are kept as written.
        assert_eq!(config["properties"]["alias"], json!({ "$ref": "#limit" }));
        // `#` is the parameters schema, whose own references resolve too.
        let root = resolve(&config, "root").unwrap();
        let reference =
            root["properties"]["config"]["properties"]["same"]["$ref"].as_str().unwrap();
        assert_eq!(config.pointer(&reference[1..]), Some(&limit));
    }

    #[test]
    fn resource_keywords_outside_schemas_keep_rebasing() {
        // A property named `$id` and an `$id` in instance data declare no
        // resource.
        let schema = json!({
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {
                        "limit": { "type": "integer" },
                        "same": { "$ref": "#/properties/config/properties/limit" }
                    }
                },
                "$id": { "type": "string" }
            },
            "required": ["config"],
            "examples": [{ "$id": "1" }]
        });
        let config = embedded_schema(&schema);
        assert_eq!(
            config["properties"]["same"],
            json!({ "$ref": "#/$defs/__parameters/properties/config/properties/limit" })
        );
    }

    #[test]
    fn nested_resources_keep_their_references() {
        // Pointers inside a parameter with its own `$id` resolve against it,
        // even where option expansion unwraps the `allOf` below the `$id`.
        let object = json!({
            "type": "object",
            "properties": {
                "v": { "type": "integer" },
                "child": { "$ref": "#" }
            }
        });
        let schema = json!({
            "type": "object",
            "properties": {
                "config": { "$id": "https://example.com/config", "allOf": [object] },
                "alias": { "$ref": "#/properties/config" }
            },
            "required": ["config"]
        });
        assert_eq!(embedded_schema(&schema), object);
    }

    #[test]
    fn regions_within_the_root_definitions_keep_only_them() {
        // The property-tree references resolve before embedding or sit in a
        // definition `items` does not use, so it needs only the root
        // definitions.
        let schema = json!({
            "$defs": {
                "item": { "type": "string" },
                "unused": { "$ref": "#/properties/items" }
            },
            "type": "object",
            "properties": {
                "items": { "type": "array", "items": { "$ref": "#/$defs/item" } },
                "alias": { "$ref": "#/properties/items" }
            },
            "required": ["items"]
        });
        let items = embedded_schema(&schema);
        assert_eq!(items["$defs"], schema["$defs"]);
        assert_eq!(items["items"], json!({ "$ref": "#/$defs/item" }));
    }

    /// The embedded JSON schema of the first parameter of `schema`, which must
    /// be required.
    fn embedded_schema(schema: &Value) -> Value {
        let arguments = arguments(schema, &Typed, &ArgumentOptions::default());
        let serialized = serde_json::to_value(&arguments).unwrap();
        let first = match serialized["type"].as_str() {
            Some("sequence") => &serialized["elements"][0],
            _ => &serialized,
        };
        first["content"]["json_schema"].clone()
    }

    #[test]
    fn shared_definitions_expand_once() {
        // Each level unions four references to the next, so expanding every
        // path would yield 4^12 options.
        let mut definitions = Map::new();
        for level in 0..12 {
            let next = json!({ "$ref": format!("#/$defs/level{}", level + 1) });
            definitions.insert(format!("level{level}"), json!({ "anyOf": vec![next; 4] }));
        }
        definitions.insert("level12".to_string(), json!({ "type": "string" }));
        check(
            json!({
                "$defs": definitions,
                "type": "object",
                "properties": { "p": { "$ref": "#/$defs/level0" } },
                "required": ["p"]
            }),
            &Untyped,
            expect![[r#"
                sequence
                  `\n`
                  sequence
                    tag `<parameter=p>` text excluding [`</parameter>`] `</parameter>`
                    `\n`
            "#]],
        );
    }

    #[test]
    fn references_that_only_cycle_accept_any_value() {
        check(
            json!({
                "$defs": {
                    "a": { "anyOf": [{ "$ref": "#/$defs/b" }] },
                    "b": { "$ref": "#/$defs/a" }
                },
                "type": "object",
                "properties": { "p": { "$ref": "#/$defs/a" } },
                "required": ["p"]
            }),
            &Untyped,
            expect![[r#"
                sequence
                  `\n`
                  sequence
                    tag `<parameter=p>` .. `</parameter>`
                      or
                        text excluding [`</parameter>`]
                        json(number where a = b, b = a)
                        json(boolean where a = b, b = a)
                        json(null where a = b, b = a)
                        json({ ... } where a = b, b = a)
                        json(any[] where a = b, b = a)
                    `\n`
            "#]],
        );
    }

    #[test]
    fn unconstrained_arguments_accept_any_parameter() {
        check(
            json!(true),
            &Typed,
            expect![[r#"
                star
                  or
                    sequence
                      `<arg key="`
                      /[a-zA-Z_][a-zA-Z0-9_]*/
                      `" type="string">`
                      text excluding [`</arg>`]
                      `</arg>`
                    sequence
                      `<arg key="`
                      /[a-zA-Z_][a-zA-Z0-9_]*/
                      `" type="number">`
                      json(number)
                      `</arg>`
                    sequence
                      `<arg key="`
                      /[a-zA-Z_][a-zA-Z0-9_]*/
                      `" type="boolean">`
                      json(boolean)
                      `</arg>`
                    sequence
                      `<arg key="`
                      /[a-zA-Z_][a-zA-Z0-9_]*/
                      `" type="null">`
                      json(null)
                      `</arg>`
                    sequence
                      `<arg key="`
                      /[a-zA-Z_][a-zA-Z0-9_]*/
                      `" type="object">`
                      json({ ... })
                      `</arg>`
                    sequence
                      `<arg key="`
                      /[a-zA-Z_][a-zA-Z0-9_]*/
                      `" type="array">`
                      json(any[])
                      `</arg>`
            "#]],
        );
        check(
            json!(false),
            &Untyped,
            expect![[r#"
                `\n`
            "#]],
        );
    }

    #[test]
    fn additional_properties_follow_declared_ones() {
        check(
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"],
                "additionalProperties": { "type": "boolean" }
            }),
            &Untyped,
            expect![[r#"
                sequence
                  `\n`
                  sequence
                    tag `<parameter=path>` text excluding [`</parameter>`] `</parameter>`
                    `\n`
                  star
                    sequence
                      sequence
                        `<parameter=`
                        /[a-zA-Z_][a-zA-Z0-9_]*/
                        `>`
                        json(boolean)
                        `</parameter>`
                      `\n`
            "#]],
        );
    }

    #[test]
    fn raw_literals_exclude_terminators_and_request_exclusions() {
        check_with(
            json!({
                "type": "object",
                "properties": { "tag": { "enum": ["ok", "a</call>b", "c</arg>d"] } },
                "required": ["tag"]
            }),
            &Typed,
            &ArgumentOptions {
                excludes: vec!["</call>".to_string()],
                ..Default::default()
            },
            expect![[r#"
                tag `<arg key="tag" type="string">` `ok` `</arg>`
            "#]],
        );
    }
}
