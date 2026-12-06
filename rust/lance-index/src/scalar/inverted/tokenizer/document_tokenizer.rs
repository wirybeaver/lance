// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_schema::{DataType, Field};
use lance_arrow::json::JsonEncoding;
use lance_core::Error;
use lance_tokenizer::{BoxTokenStream, TextAnalyzer, Token, TokenStream};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::str::FromStr;

/// Document type for full text search.
#[derive(Debug, Clone)]
pub enum DocType {
    Text,
    Json,
}

/// Controls how JSON documents are represented inside the inverted index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonTokenizerMode {
    /// Emit one token stream for each source JSON document.
    SingleDocument,
    /// Flatten arrays into multiple sub-doc token streams for each source JSON document.
    FlattenedSubDocs,
}

impl JsonTokenizerMode {
    pub(crate) fn predicates(self, text: &str) -> impl Iterator<Item = &str> {
        let mut escaped = false;
        text.split(move |ch| {
            if self == Self::FlattenedSubDocs && !escaped && ch == '\\' {
                escaped = true;
                return false;
            }
            let delimiter = !escaped && ch == ';';
            escaped = false;
            delimiter
        })
    }

    pub(crate) fn split_triplet(self, token: &str) -> Option<(&str, &str, &str)> {
        let path_end = match self {
            Self::SingleDocument => token.find(',')?,
            Self::FlattenedSubDocs => {
                let mut bytes = token.bytes().enumerate();
                loop {
                    match bytes.next()? {
                        (offset, b',') => break offset,
                        (_, b'\\') => {
                            bytes.next()?;
                        }
                        _ => {}
                    }
                }
            }
        };
        let (value_type, value) = token[path_end + 1..].split_once(',')?;
        Some((&token[..path_end], value_type, value))
    }
}

impl AsRef<str> for JsonTokenizerMode {
    fn as_ref(&self) -> &str {
        match self {
            Self::SingleDocument => "single_document",
            Self::FlattenedSubDocs => "flattened_sub_docs",
        }
    }
}

impl FromStr for JsonTokenizerMode {
    type Err = Error;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "single_document" => Ok(Self::SingleDocument),
            "flattened_sub_docs" => Ok(Self::FlattenedSubDocs),
            _ => Err(Error::invalid_input(format!(
                "unknown JSON tokenizer mode {value:?}; expected 'single_document' or 'flattened_sub_docs'"
            ))),
        }
    }
}

impl AsRef<str> for DocType {
    fn as_ref(&self) -> &str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
        }
    }
}

impl TryFrom<&Field> for DocType {
    type Error = lance_core::Error;

    fn try_from(field: &Field) -> Result<Self, Self::Error> {
        // JSON text is also `Utf8`, so it must be recognized before plain text.
        if JsonEncoding::of_field(field).is_some() {
            return Ok(Self::Json);
        }
        match field.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(Self::Text),
            DataType::List(field) | DataType::LargeList(field)
                if matches!(
                    field.data_type(),
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) =>
            {
                Ok(Self::Text)
            }
            _ => Err(lance_core::Error::invalid_input_source(
                format!("field {} is not json", field.name()).into(),
            )),
        }
    }
}

impl DocType {
    /// Get the length of the prefix before value.
    ///  - JSON Token: path,type,value
    ///  - Text Token: value
    pub fn prefix_len(&self, token: &str) -> usize {
        match self {
            Self::Json => {
                if let Some(pos) = token.find(',')
                    && let Some(second_pos) = token[pos + 1..].find(',')
                {
                    return pos + second_pos + 2;
                }
                panic!("json token must be in format of <path>,<type>,<value>")
            }
            Self::Text => 0,
        }
    }
}

/// Lance full text search tokenizer.
///
/// Search text and indexed documents can require different tokenization. For JSON:
/// 1. Query text is a triplet <path,type,value>, something like `a.b,str,123`. We shouldn't use
///    json in search, because it would be too complicated.
/// 2. Document text is a json string.
pub trait LanceTokenizer: Send + Sync + std::fmt::Debug {
    /// Tokenize query text for search.
    fn token_stream_for_search<'a>(&'a mut self, query_text: &'a str) -> BoxTokenStream<'a>;
    /// Tokenize document text for index.
    fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a>;
    /// Visit each token of a document without allocating a boxed token stream.
    /// Return `false` from `f` to stop iteration early.
    fn for_each_doc_token(&mut self, text: &str, f: &mut dyn FnMut(&Token) -> bool) {
        let mut stream = self.token_stream_for_doc(text);
        while stream.advance() {
            if !f(stream.token()) {
                break;
            }
        }
    }
    /// Tokenize document text into one or more internal inverted-index documents.
    fn token_streams_for_doc(&mut self, text: &str) -> lance_core::Result<Vec<Vec<Token>>> {
        let mut stream = self.token_stream_for_doc(text);
        let mut tokens = Vec::new();
        while let Some(token) = stream.try_next().map_err(Error::invalid_input)? {
            tokens.push(token.clone());
        }
        Ok(vec![tokens])
    }
    /// Token streams with row-local node and parent IDs for flattened JSON.
    fn documents_with_parents(&mut self, text: &str) -> lance_core::Result<Vec<JsonDocumentNode>> {
        Ok(self
            .token_streams_for_doc(text)?
            .into_iter()
            .map(|tokens| JsonDocumentNode {
                id: 0,
                parent: 0,
                tokens,
            })
            .collect())
    }
    /// Clone the tokenizer.
    fn box_clone(&self) -> Box<dyn LanceTokenizer>;
    /// Get document type.
    fn doc_type(&self) -> DocType;
    /// Get the JSON tokenization mode, if this tokenizer handles JSON documents.
    fn json_tokenizer_mode(&self) -> Option<JsonTokenizerMode> {
        None
    }

    /// Whether tokens sharing a position are aliases for BM25 document length.
    ///
    /// Split code identifiers retain the original without adding another word
    /// at the first subword's position. Other tokenizers keep token-count norms.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_index::scalar::InvertedIndexParams;
    ///
    /// let tokenizer = InvertedIndexParams::code().split_identifiers(true).build()?;
    /// assert!(tokenizer.discount_overlaps());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn discount_overlaps(&self) -> bool {
        false
    }

    /// Whether query tokens form independent term groups regardless of position.
    ///
    /// Ngrams emit a placeholder position of zero, which does not indicate
    /// alternatives. Query collection gives each of these tokens its own group;
    /// other tokenizers retain genuine same-position alternatives.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_index::scalar::InvertedIndexParams;
    ///
    /// let tokenizer = InvertedIndexParams::default().base_tokenizer("ngram".into()).build()?;
    /// assert!(tokenizer.query_tokens_are_independent());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn query_tokens_are_independent(&self) -> bool {
        false
    }
}

impl Clone for Box<dyn LanceTokenizer> {
    fn clone(&self) -> Self {
        self.box_clone()
    }
}

#[derive(Clone)]
pub struct TextTokenizer {
    tokenizer: TextAnalyzer,
    pub(super) discount_overlaps: bool,
    pub(super) has_independent_query_tokens: bool,
}

impl std::fmt::Debug for TextTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TextTokenizer")
    }
}

impl TextTokenizer {
    pub fn new(tokenizer: TextAnalyzer) -> Self {
        Self {
            tokenizer,
            discount_overlaps: false,
            has_independent_query_tokens: false,
        }
    }
}

impl LanceTokenizer for TextTokenizer {
    fn token_stream_for_search<'a>(&'a mut self, query_text: &'a str) -> BoxTokenStream<'a> {
        self.tokenizer.token_stream(query_text)
    }

    fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a> {
        self.tokenizer.token_stream(text)
    }

    fn for_each_doc_token(&mut self, text: &str, f: &mut dyn FnMut(&Token) -> bool) {
        self.tokenizer.for_each_token(text, f);
    }

    fn box_clone(&self) -> Box<dyn LanceTokenizer> {
        Box::new(self.clone())
    }

    fn doc_type(&self) -> DocType {
        DocType::Text
    }

    fn discount_overlaps(&self) -> bool {
        self.discount_overlaps
    }

    fn query_tokens_are_independent(&self) -> bool {
        self.has_independent_query_tokens
    }
}

#[derive(Clone)]
pub struct JsonTokenizer {
    tokenizer: TextAnalyzer,
    mode: JsonTokenizerMode,
}

impl JsonTokenizer {
    pub fn new(tokenizer: TextAnalyzer) -> Self {
        Self {
            tokenizer,
            mode: JsonTokenizerMode::SingleDocument,
        }
    }

    #[doc(hidden)]
    pub fn with_mode(mut self, mode: JsonTokenizerMode) -> Self {
        self.mode = mode;
        self
    }
}

impl std::fmt::Debug for JsonTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsonTokenizer")
            .field("mode", &self.mode)
            .finish()
    }
}

impl LanceTokenizer for JsonTokenizer {
    fn token_stream_for_search<'a>(&'a mut self, query_text: &'a str) -> BoxTokenStream<'a> {
        match flatten_triplet(query_text, self.mode, &mut self.tokenizer) {
            Ok(tokens) => BoxTokenStream::new(OwnedTokenStream::new(tokens)),
            Err(error) => BoxTokenStream::new(OwnedTokenStream::new(Vec::new())).with_error(error),
        }
    }

    fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a> {
        if self.mode == JsonTokenizerMode::FlattenedSubDocs {
            return BoxTokenStream::new(OwnedTokenStream::new(Vec::new())).with_error(
                "flattened_sub_docs mode requires token_streams_for_doc; \
                 token_stream_for_doc only supports single_document mode",
            );
        }
        match self.token_streams_for_doc(text) {
            Ok(documents) => BoxTokenStream::new(OwnedTokenStream::new(
                documents.into_iter().next().unwrap_or_default(),
            )),
            Err(error) => {
                BoxTokenStream::new(OwnedTokenStream::new(Vec::new())).with_error(error.to_string())
            }
        }
    }

    fn token_streams_for_doc(&mut self, text: &str) -> lance_core::Result<Vec<Vec<Token>>> {
        Ok(self
            .documents_with_parents(text)?
            .into_iter()
            .map(|node| node.tokens)
            .collect())
    }

    fn documents_with_parents(&mut self, text: &str) -> lance_core::Result<Vec<JsonDocumentNode>> {
        let value: Value = serde_json::from_slice(text.as_bytes()).map_err(|err| {
            Error::invalid_input(format!(
                "failed to parse JSON document for FTS indexing: {err}"
            ))
        })?;

        match self.mode {
            JsonTokenizerMode::SingleDocument => {
                let mut tokens = Vec::new();
                let mut position = 0;
                flatten_json(&value, "", &mut tokens, &mut position, &mut self.tokenizer);
                Ok(vec![JsonDocumentNode {
                    id: 0,
                    parent: 0,
                    tokens,
                }])
            }
            JsonTokenizerMode::FlattenedSubDocs => JsonFlattener {
                tokenizer: &mut self.tokenizer,
                nodes: vec![JsonDocumentNode::default()],
            }
            .tokenize(&value),
        }
    }

    fn box_clone(&self) -> Box<dyn LanceTokenizer> {
        Box::new(self.clone())
    }

    fn doc_type(&self) -> DocType {
        DocType::Json
    }

    fn json_tokenizer_mode(&self) -> Option<JsonTokenizerMode> {
        Some(self.mode)
    }
}

fn flatten_triplet(
    text: &str,
    mode: JsonTokenizerMode,
    tokenizer: &mut TextAnalyzer,
) -> Result<Vec<Token>, String> {
    let mut token_vec = Vec::new();
    let mut idx = 0;

    for triple in mode.predicates(text) {
        let (field, v_type, value) = mode
            .split_triplet(triple)
            .ok_or_else(|| format!("Invalid triple format: {triple}"))?;
        let (field, index_tokens) = match mode {
            JsonTokenizerMode::SingleDocument => (field.to_string(), Vec::new()),
            JsonTokenizerMode::FlattenedSubDocs => normalize_flattened_json_path(field)?,
        };

        let value = if mode == JsonTokenizerMode::FlattenedSubDocs && value.contains('\\') {
            let mut decoded = String::with_capacity(value.len());
            let mut chars = value.chars().peekable();
            while let Some(ch) = chars.next() {
                if ch == '\\'
                    && let Some(escaped) = chars.next_if(|c| matches!(c, ';' | '\\'))
                {
                    decoded.push(escaped);
                } else {
                    decoded.push(ch);
                }
            }
            Cow::Owned(decoded)
        } else {
            Cow::Borrowed(value)
        };
        for index_token in index_tokens {
            token_vec.push(Token {
                offset_from: 0,
                offset_to: 0,
                position: idx,
                text: index_token,
                position_length: 1,
            });
            idx += 1;
        }

        match v_type {
            "number" | "bool" | "null" => {
                let token = Token {
                    offset_from: 0,
                    offset_to: 0,
                    position: idx,
                    text: format!("{},{},{}", field, v_type, value),
                    position_length: 1,
                };
                token_vec.push(token);
                idx += 1;
            }
            "str" => {
                let mut tokens = tokenizer.token_stream(value.as_ref());
                while let Some(token) = tokens.next() {
                    token_vec.push(Token {
                        offset_from: 0,
                        offset_to: 0,
                        position: idx,
                        text: format!("{},{},{}", field, v_type, token.text),
                        position_length: 1,
                    });
                    idx += 1;
                }
            }
            _ => {
                return Err(format!("Invalid triple type: {}", v_type));
            }
        }
    }
    Ok(token_vec)
}

fn normalize_flattened_json_path(path: &str) -> Result<(String, Vec<String>), String> {
    let mut normalized = String::with_capacity(path.len());
    let mut index_tokens = Vec::new();
    let mut chars = path.chars();

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            // Keep the stored spelling and skip bracket parsing for a literal '['.
            let Some(escaped @ ('.' | '\\' | '[' | ']' | ',' | 'e' | ';')) = chars.next() else {
                return Err(format!("invalid escape in JSON path {path:?}"));
            };
            if escaped != ';' {
                normalized.push('\\');
            }
            normalized.push(escaped);
            continue;
        }
        if ch != '[' {
            normalized.push(ch);
            continue;
        }

        let mut array_index = String::new();
        let mut found_right_bracket = false;
        for bracket_ch in chars.by_ref() {
            if bracket_ch == ']' {
                found_right_bracket = true;
                break;
            }
            array_index.push(bracket_ch);
        }
        if !found_right_bracket {
            return Err(format!("missing right bracket in JSON path {path:?}"));
        }
        if array_index.is_empty() {
            return Err(format!("empty array index in JSON path {path:?}"));
        }
        if array_index != "*" {
            if !array_index.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(format!(
                    "unsupported array index {array_index:?} in JSON path {path:?}; \
                     expected a non-negative decimal index or '*'"
                ));
            }
            let index = array_index.parse::<usize>().map_err(|_| {
                format!("array index {array_index:?} in JSON path {path:?} does not fit in usize")
            })?;
            // Canonicalize leading zeros so equivalent indexes produce the same token.
            index_tokens.push(format!("{normalized}$idx,ordinal,{index}"));
        }
        normalized.push('.');
    }

    Ok((normalized, index_tokens))
}

fn flatten_json(
    value: &Value,
    prefix: &str,
    out: &mut Vec<Token>,
    position: &mut usize,
    tokenizer: &mut TextAnalyzer,
) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let next_prefix = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{}.{}", prefix, k)
                };
                flatten_json(v, &next_prefix, out, position, tokenizer);
            }
        }
        Value::Array(arr) => {
            for v in arr.iter() {
                flatten_json(v, prefix, out, position, tokenizer);
            }
        }
        Value::String(text) => {
            let mut tokens = tokenizer.token_stream(text);
            while let Some(token) = tokens.next() {
                let token = Token {
                    offset_from: 0,
                    offset_to: 0,
                    position: *position,
                    text: format!("{},{},{}", prefix, "str", token.text),
                    position_length: 1,
                };
                *position += 1;
                out.push(token);
            }
        }
        _ => {
            let value_type = match value {
                Value::Null => "null",
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                _ => unreachable!(),
            };
            let token = Token {
                offset_from: 0,
                offset_to: 0,
                position: *position,
                text: format!("{},{},{}", prefix, value_type, value),
                position_length: 1,
            };
            *position += 1;
            out.push(token);
        }
    }
}

/// A posting document and its immediate parent within one JSON row.
#[derive(Default)]
pub struct JsonDocumentNode {
    pub id: u32,
    pub parent: u32,
    pub tokens: Vec<Token>,
}

struct JsonFlattener<'a> {
    tokenizer: &'a mut TextAnalyzer,
    nodes: Vec<JsonDocumentNode>,
}

impl JsonFlattener<'_> {
    fn tokenize(mut self, value: &Value) -> lance_core::Result<Vec<JsonDocumentNode>> {
        self.visit(0, "", value)?;
        if self.nodes[0].tokens.is_empty() {
            self.nodes.remove(0);
        }
        Ok(self.nodes)
    }

    fn visit(&mut self, node: u32, path: &str, value: &Value) -> lance_core::Result<()> {
        match value {
            Value::Object(fields) => {
                for (key, value) in fields {
                    self.visit(node, &json_field_path(path, key), value)?;
                }
            }
            Value::Array(values) => {
                let element_path = format!("{path}.");
                for (index, value) in values.iter().enumerate() {
                    let id = u32::try_from(self.nodes.len()).map_err(|_| {
                        Error::invalid_input(format!(
                            "JSON node ID {} exceeds the uint32 format limit",
                            self.nodes.len()
                        ))
                    })?;
                    self.nodes.push(JsonDocumentNode {
                        id,
                        parent: node,
                        tokens: vec![Token {
                            text: format!("{path}$idx,ordinal,{index}"),
                            position: 0,
                            position_length: 1,
                            offset_from: 0,
                            offset_to: 0,
                        }],
                    });
                    self.visit(id, &element_path, value)?;
                }
            }
            scalar => {
                let tokens = &mut self.nodes[node as usize].tokens;
                let mut position = tokens.len();
                flatten_json(scalar, path, tokens, &mut position, self.tokenizer);
            }
        }
        Ok(())
    }
}

fn json_field_path(prefix: &str, key: &str) -> String {
    let mut path = String::with_capacity(prefix.len() + key.len() + 1);
    path.push_str(prefix);
    if !prefix.is_empty() {
        path.push('.');
    }
    if key.is_empty() {
        path.push_str(r"\e");
    }
    for ch in key.chars() {
        if matches!(ch, '.' | '\\' | '[' | ']' | ',') {
            path.push('\\');
        }
        path.push(ch);
    }
    path
}

struct OwnedTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl OwnedTokenStream {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, index: 0 }
    }
}

impl TokenStream for OwnedTokenStream {
    fn advance(&mut self) -> bool {
        if self.index < self.tokens.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

#[cfg(test)]
mod tests {
    use crate::scalar::inverted::query::try_collect_query_tokens;
    use crate::scalar::inverted::tokenizer::document_tokenizer::{
        DocType, JsonTokenizer, JsonTokenizerMode, LanceTokenizer, flatten_json, flatten_triplet,
    };
    use arrow_schema::{DataType, Field};
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::{ARROW_JSON_EXT_NAME, json_field};
    use lance_core::Error;
    use lance_tokenizer::{SimpleTokenizer, TextAnalyzer, Token};
    use rstest::rstest;
    use serde_json::Value;
    use std::collections::HashMap;

    /// A JSON column is tokenized as JSON whether it holds stored JSONB or
    /// Arrow JSON text; plain strings stay text.
    #[rstest]
    #[case::jsonb(json_field("doc", true), "json")]
    #[case::arrow_json_text(
        Field::new("doc", DataType::Utf8, true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )])),
        "json"
    )]
    #[case::plain_text(Field::new("doc", DataType::Utf8, true), "text")]
    fn test_doc_type_of_field(#[case] field: Field, #[case] expected: &str) {
        assert_eq!(DocType::try_from(&field).unwrap().as_ref(), expected);
    }

    #[test]
    fn test_json_tokenizer() {
        let text = r#"{
          "a": 1,
          "b": [
            {"c": "d"},
            {"c": "e"}
          ]
        }"#;
        let mut tokenizer =
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build());
        assert_eq!(
            tokenizer.json_tokenizer_mode(),
            Some(JsonTokenizerMode::SingleDocument)
        );
        let mut stream = tokenizer.token_stream_for_doc(text);

        let mut tokens: Vec<Token> = vec![];
        while let Some(token) = stream.next() {
            tokens.push(token.clone());
        }

        assert_eq!(tokens.len(), 3);
        assert_token(&tokens[0], 0, "a,number,1");
        assert_token(&tokens[1], 1, "b.c,str,d");
        assert_token(&tokens[2], 2, "b.c,str,e");
    }

    #[test]
    fn test_flatten_json_text() {
        let json = r#"{
              "a": 1,
              "b": [
                {"c": "hello world"},
                {"c": "e"}
              ],
              "c": true,
              "d": null,
              "e": {
                "f": 1.0
              }
          }"#;
        let value: Value = serde_json::from_str(json).unwrap();

        let mut tokens = vec![];
        let mut tokenizer = TextAnalyzer::builder(SimpleTokenizer::default()).build();
        let mut position = 0;
        flatten_json(&value, "", &mut tokens, &mut position, &mut tokenizer);

        assert_eq!(7, tokens.len());
        assert_token(&tokens[0], 0, "a,number,1");
        assert_token(&tokens[1], 1, "b.c,str,hello");
        assert_token(&tokens[2], 2, "b.c,str,world");
        assert_token(&tokens[3], 3, "b.c,str,e");
        assert_token(&tokens[4], 4, "c,bool,true");
        assert_token(&tokens[5], 5, "d,null,null");
        assert_token(&tokens[6], 6, "e.f,number,1.0");
    }

    #[test]
    fn test_flatten_triplet() {
        let text = r#"a,number,1;b.c,str,d;b.c,str,e;d,str,hello world;e,number,1.0"#;
        let mut tokenizer = TextAnalyzer::builder(SimpleTokenizer::default()).build();
        let tokens =
            flatten_triplet(text, JsonTokenizerMode::SingleDocument, &mut tokenizer).unwrap();

        assert_eq!(tokens.len(), 6);
        assert_token(&tokens[0], 0, "a,number,1");
        assert_token(&tokens[1], 1, "b.c,str,d");
        assert_token(&tokens[2], 2, "b.c,str,e");
        assert_token(&tokens[3], 3, "d,str,hello");
        assert_token(&tokens[4], 4, "d,str,world");
        assert_token(&tokens[5], 5, "e,number,1.0");
    }

    #[rstest]
    #[case::missing_type("brown", "Invalid triple format: brown")]
    #[case::invalid_type("title,string,brown", "Invalid triple type: string")]
    fn test_invalid_json_search_query(#[case] query: &str, #[case] expected_message: &str) {
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(JsonTokenizer::new(
            TextAnalyzer::builder(SimpleTokenizer::default()).build(),
        ));
        let error = try_collect_query_tokens(query, &mut tokenizer)
            .err()
            .expect("invalid JSON search query should fail");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_message), "{error}");
    }

    #[test]
    fn test_flattened_mode_rejects_single_document_stream() {
        let mut tokenizer =
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs);
        let mut stream = tokenizer.token_stream_for_doc(r#"{"a":1}"#);
        let error = stream
            .try_next()
            .expect_err("flattened mode must not use the single-document API");

        assert!(error.contains("requires token_streams_for_doc"), "{error}");
        assert!(stream.try_next().unwrap().is_none());
    }

    #[rstest]
    #[case::exact(
        "foo[00].bar[01],str,y",
        &[
            "foo$idx,ordinal,0",
            "foo..bar$idx,ordinal,1",
            "foo..bar.,str,y",
        ]
    )]
    #[case::wildcard("foo[*].bar[*],str,y", &["foo..bar.,str,y"])]
    #[case::literal_field_then_array(r"a\.b\[0\][1],number,1", &[r"a\.b\[0\]$idx,ordinal,1", r"a\.b\[0\].,number,1"])]
    fn test_flattened_json_search_paths(#[case] query: &str, #[case] expected_tokens: &[&str]) {
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let tokens = try_collect_query_tokens(query, &mut tokenizer).unwrap();
        let actual_tokens = (0..tokens.len())
            .map(|index| tokens.get_token(index))
            .collect::<Vec<_>>();

        assert_eq!(actual_tokens, expected_tokens);
    }

    #[rstest]
    #[case::empty_index("a[],str,x", "empty array index")]
    #[case::missing_right_bracket("a[0,str,x", "missing right bracket")]
    #[case::non_numeric_index("a[foo],str,x", "unsupported array index")]
    #[case::negative_index("a[-1],str,x", "unsupported array index")]
    #[case::floating_point_index("a[1.2],str,x", "unsupported array index")]
    fn test_invalid_flattened_json_search_path(
        #[case] query: &str,
        #[case] expected_message: &str,
    ) {
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let error = try_collect_query_tokens(query, &mut tokenizer)
            .err()
            .expect("invalid JSON path should fail");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_message), "{error}");
    }

    #[test]
    fn test_flattened_json_rejects_overflowing_array_index() {
        let index = (usize::MAX as u128 + 1).to_string();
        let query = format!("a[{index}],str,x");
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let error = try_collect_query_tokens(&query, &mut tokenizer)
            .err()
            .expect("overflowing JSON path index should fail");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("does not fit in usize"),
            "{error}"
        );
    }

    #[test]
    fn test_flattened_json_preserves_nested_array_paths() {
        assert_sub_docs(
            r#"{"foo":[{"bar":["x","y"]},{"bar":"z"}]}"#,
            &[
                "foo$idx,ordinal,0",
                "foo..bar$idx,ordinal,0;foo..bar.,str,x",
                "foo..bar$idx,ordinal,1;foo..bar.,str,y",
                "foo$idx,ordinal,1;foo..bar,str,z",
            ],
        );
    }

    #[test]
    fn test_flattened_json_empty_and_null_values() {
        assert_sub_docs(
            r#"{"empty_array":[],"empty_object":{},"array":[null],"object":{"null":null}}"#,
            &[
                "array$idx,ordinal,0;array.,null,null",
                "object.null,null,null",
            ],
        );
        assert_sub_docs(r#"{"empty_array":[],"empty_object":{}}"#, &[]);
    }

    fn assert_token(token: &Token, position: usize, text: &str) {
        assert_eq!(
            token.position, position,
            "expected position {position} but {token:?}"
        );
        assert_eq!(
            token.text.as_str(),
            text,
            "expected text {text} but {token:?}"
        );
    }

    #[test]
    fn test_array_ordinal_and_numeric_field_have_distinct_tokens() {
        assert_sub_docs(r#"{"a":[0]}"#, &["a$idx,ordinal,0;a.,number,0"]);
        assert_sub_docs(r#"{"a$idx":0}"#, &["a$idx,number,0"]);
    }

    #[test]
    fn test_flattened_paths_distinguish_literal_and_structural_steps() {
        assert_sub_docs(
            r#"{"a":[{"b":1}], "a..b":1, "a,str,x":1, "":{"[0]":2}, "\\e":3}"#,
            &[
                r"a$idx,ordinal,0;a..b,number,1",
                r"a\.\.b,number,1;a\,str\,x,number,1;\e.\[0\],number,2;\\e,number,3",
            ],
        );
    }

    fn assert_sub_docs(json: &str, expected: &[&str]) {
        let mut actual =
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs)
                .token_streams_for_doc(json)
                .unwrap()
                .into_iter()
                .map(|tokens| sorted_tokens(tokens.into_iter().map(|token| token.text)))
                .collect::<Vec<_>>();
        actual.sort();
        let mut expected = expected
            .iter()
            .map(|sub_doc| sorted_tokens(sub_doc.split(';')))
            .collect::<Vec<_>>();
        expected.sort();
        assert_eq!(actual, expected);
    }

    fn sorted_tokens(tokens: impl IntoIterator<Item = impl Into<String>>) -> Vec<String> {
        let mut tokens = tokens.into_iter().map(Into::into).collect::<Vec<String>>();
        tokens.sort();
        tokens
    }
}
