// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Evaluate one JSON Match at the common array ancestor of its predicates.
use std::collections::{BTreeMap, HashMap};

use lance_core::{Error, Result};
use lance_select::RowAddrTreeMap;

use super::document_tokenizer::JsonTokenizerMode;
use super::query::{Operator, Tokens};

type Node = (u64, u32);
type Scores = HashMap<Node, f32>;

#[derive(Default)]
struct ArrayScope {
    // Value groups within a positional OR predicate can match independently.
    alternatives: Vec<usize>,
    groups: Vec<usize>,
    children: BTreeMap<String, Self>,
}

// A run of N dots encodes N-1 array steps followed by an object separator.
// At the end of a path all N dots are array steps. Escaped dots are literal.
fn array_scopes(term: &str) -> Result<Vec<&str>> {
    let (path, kind, _) = JsonTokenizerMode::FlattenedSubDocs
        .split_triplet(term)
        .ok_or_else(|| Error::invalid_input(format!("invalid JSON lookup token {term:?}")))?;
    let path = if kind == "ordinal" {
        path.strip_suffix("$idx")
            .ok_or_else(|| Error::invalid_input(format!("invalid JSON ordinal {term:?}")))?
    } else {
        path
    };
    let mut steps = Vec::new();
    let mut bytes = path.bytes().enumerate().peekable();
    while let Some((start, byte)) = bytes.next() {
        match byte {
            b'\\' => {
                bytes.next();
            }
            b'.' => {
                let mut end = start + 1;
                while bytes.next_if(|(_, b)| *b == b'.').is_some() {
                    end += 1;
                }
                let array_end = end - usize::from(end < path.len());
                for i in start..array_end {
                    steps.push(&path[..i]);
                }
            }
            _ => {}
        }
    }
    if kind == "ordinal" {
        steps.push(path);
    }
    Ok(steps)
}

/// Collect scored node hits before projecting through the row-local parent tree.
#[doc(hidden)]
pub struct JsonMatch {
    root: ArrayScope,
    parents: HashMap<Node, u32>,
    groups: Vec<Scores>,
    slots: Vec<usize>,
    depths: Vec<usize>,
    positional: Vec<ArrayScope>,
    operator: Operator,
}

impl JsonMatch {
    /// Same-scope terms can run through the ordinary posting intersection.
    pub(crate) fn needs_parent_join(tokens: &Tokens, operator: Operator) -> Result<bool> {
        if operator == Operator::Or && !tokens.json_predicates().is_empty() {
            return Ok(true);
        }
        let mut terms = tokens.into_iter();
        let Some(first) = terms.next() else {
            return Ok(false);
        };
        let first = array_scopes(first)?;
        for term in terms {
            if array_scopes(term)? != first {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn new(tokens: &Tokens, operator: Operator) -> Result<Self> {
        let mut result = Self {
            root: ArrayScope::default(),
            parents: HashMap::new(),
            groups: Vec::new(),
            slots: Vec::with_capacity(tokens.len()),
            depths: Vec::with_capacity(tokens.len()),
            positional: Vec::new(),
            operator,
        };
        let mut groups: BTreeMap<u32, (usize, Vec<&str>)> = BTreeMap::new();
        for (i, term) in tokens.into_iter().enumerate() {
            let group = tokens.term_group(i);
            let slot = match groups.entry(group) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.get().0,
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let slot = result.groups.len();
                    result.groups.push(Scores::new());
                    let path = array_scopes(term)?;
                    result.depths.push(path.len());
                    entry.insert((slot, path));
                    slot
                }
            };
            result.slots.push(slot);
        }

        if operator == Operator::Or {
            for predicate in tokens.json_predicates() {
                let mut scope = ArrayScope::default();
                // A missing ordinal after fuzzy expansion invalidates only this predicate.
                let complete = predicate
                    .ordinals
                    .clone()
                    .all(|id| groups.contains_key(&id))
                    && predicate.values.clone().any(|id| groups.contains_key(&id));
                for group in predicate.ordinals.clone().chain(predicate.values.clone()) {
                    if let Some((slot, path)) = groups.remove(&group) {
                        let node = scope.descendant(path);
                        if predicate.values.contains(&group) {
                            node.alternatives.push(slot);
                        } else {
                            node.groups.push(slot);
                        }
                    }
                }
                if complete {
                    result.positional.push(scope);
                }
            }
        }
        for (slot, path) in groups.into_values() {
            result.root.descendant(path).groups.push(slot);
        }
        Ok(result)
    }

    /// A hit supplies its own parent. Only deeper paths can require another
    /// non-root ancestor whose document did not match a token.
    pub(crate) fn add_posting(
        &mut self,
        term: usize,
        row: u64,
        node: u32,
        parent: u32,
        score: f32,
    ) {
        self.add_hit(term, row, node, score);
        self.add_node(row, node, parent);
        if self.depths[self.slots[term]] == 2 {
            self.add_node(row, parent, 0);
        }
    }

    pub(crate) fn rows_missing_parents(&self) -> RowAddrTreeMap {
        self.parents
            .iter()
            .filter_map(|(&(row, _), &parent)| {
                (parent != 0 && !self.parents.contains_key(&(row, parent))).then_some(row)
            })
            .collect()
    }

    pub fn add_node(&mut self, row: u64, node: u32, parent: u32) {
        self.parents.insert((row, node), parent);
    }

    pub fn add_hit(&mut self, term: usize, row: u64, node: u32, score: f32) {
        self.groups[self.slots[term]]
            .entry((row, node))
            .and_modify(|best| *best = best.max(score))
            .or_insert(score);
    }

    pub fn finish(mut self) -> Result<Vec<(u64, f32)>> {
        let mut rows = self
            .root
            .evaluate(&self.parents, &mut self.groups, self.operator)?;
        // Each positional predicate joins its own ordinal(s) before contributing to the OR.
        for scope in self.positional {
            add_scores(
                &mut rows,
                scope.evaluate(&self.parents, &mut self.groups, Operator::And)?,
            );
        }
        Ok(rows
            .into_iter()
            .map(|((row, _), score)| (row, score))
            .collect())
    }
}

fn add_scores(target: &mut Scores, hits: Scores) {
    for (node, score) in hits {
        *target.entry(node).or_default() += score;
    }
}

impl ArrayScope {
    fn descendant(&mut self, path: Vec<&str>) -> &mut Self {
        let mut scope = self;
        for array in path {
            scope = scope.children.entry(array.to_owned()).or_default();
        }
        scope
    }

    fn evaluate(
        self,
        parents: &HashMap<Node, u32>,
        groups: &mut [Scores],
        operator: Operator,
    ) -> Result<Scores> {
        let mut operands = Vec::with_capacity(self.groups.len() + self.children.len());
        if !self.alternatives.is_empty() {
            let mut values = Scores::new();
            for slot in self.alternatives {
                add_scores(&mut values, std::mem::take(&mut groups[slot]));
            }
            operands.push(values);
        }
        for i in self.groups {
            operands.push(std::mem::take(&mut groups[i]));
        }
        for child in self.children.into_values() {
            let mut projected = Scores::new();
            for (node, score) in child.evaluate(parents, groups, operator)? {
                let parent = parents.get(&node).ok_or_else(|| {
                    Error::index(format!(
                        "missing JSON parent for row {} node {}",
                        node.0, node.1
                    ))
                })?;
                projected
                    .entry((node.0, *parent))
                    .and_modify(|best| *best = best.max(score))
                    .or_insert(score);
            }
            operands.push(projected);
        }
        Ok(operands
            .into_iter()
            .reduce(|mut left, right| {
                match operator {
                    Operator::And => left.retain(|node, score| {
                        right.get(node).is_some_and(|other| {
                            *score += other;
                            true
                        })
                    }),
                    Operator::Or => add_scores(&mut left, right),
                }
                left
            })
            .unwrap_or_default())
    }
}
