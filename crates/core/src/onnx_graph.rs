//! Writes ONNX graphs whose weights stay where they are, in a `.safetensors` checkpoint.
//!
//! ONNX tensors may point at a byte range of any file beside the graph, and safetensors stores raw
//! little-endian tensors, so a checkpoint runs without converting or copying its weights.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};

use crate::proto::{put, put_int, put_text};
use crate::safetensors::Tensor;

const FLOAT: i64 = 1;
const INT64: i64 = 7;

/// A value flowing through the graph, by name.
pub type Value = String;

pub enum Attr<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [i64]),
    Float(&'a str, f32),
}

pub struct Graph {
    weights: HashMap<String, Tensor>,
    /// Weights already in the graph, by checkpoint name.
    loaded: HashMap<String, Value>,
    nodes: Vec<u8>,
    initializers: Vec<u8>,
    count: usize,
}

impl Graph {
    pub fn new(weights: HashMap<String, Tensor>) -> Self {
        Graph { weights, loaded: HashMap::new(), nodes: Vec::new(), initializers: Vec::new(), count: 0 }
    }

    fn name(&mut self, what: &str) -> Value {
        self.count += 1;
        format!("{what}_{}", self.count)
    }

    pub fn op(&mut self, op: &str, inputs: &[&str], attrs: &[Attr]) -> Value {
        let out = self.name(op);
        // NodeProto: input = 1, output = 2, name = 3, op_type = 4, attribute = 5.
        let mut node = Vec::new();
        for i in inputs {
            put_text(&mut node, 1, i);
        }
        put_text(&mut node, 2, &out);
        put_text(&mut node, 3, &out);
        put_text(&mut node, 4, op);
        for attr in attrs {
            // AttributeProto: name = 1, f = 2, i = 3, ints = 8, type = 20 (FLOAT 1, INT 2, INTS 7).
            let mut a = Vec::new();
            let kind = match attr {
                Attr::Float(name, v) => {
                    put_text(&mut a, 1, name);
                    put(&mut a, 2, 5, &v.to_le_bytes());
                    1
                }
                Attr::Int(name, v) => {
                    put_text(&mut a, 1, name);
                    put_int(&mut a, 3, *v);
                    2
                }
                Attr::Ints(name, v) => {
                    put_text(&mut a, 1, name);
                    v.iter().for_each(|&v| put_int(&mut a, 8, v));
                    7
                }
            };
            put_int(&mut a, 20, kind);
            put(&mut node, 5, 2, &a);
        }
        put(&mut self.nodes, 1, 2, &node);
        out
    }

    // TensorProto: dims = 1, data_type = 2, name = 8, raw_data = 9, external_data = 13, data_location = 14.
    fn constant(&mut self, kind: i64, dims: &[usize], raw: &[u8]) -> Value {
        let name = self.name("const");
        let mut t = Vec::new();
        dims.iter().for_each(|&d| put_int(&mut t, 1, d as i64));
        put_int(&mut t, 2, kind);
        put_text(&mut t, 8, &name);
        put(&mut t, 9, 2, raw);
        put(&mut self.initializers, 5, 2, &t);
        name
    }

    pub fn ints(&mut self, dims: &[usize], v: &[i64]) -> Value {
        self.constant(INT64, dims, &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    }

    pub fn float(&mut self, v: f32) -> Value {
        self.constant(FLOAT, &[], &v.to_le_bytes())
    }

    pub fn has(&self, weight: &str) -> bool {
        self.weights.contains_key(weight)
    }

    pub fn shape(&self, weight: &str) -> Result<&[usize]> {
        Ok(&self.weights.get(weight).with_context(|| format!("the checkpoint has no '{weight}'"))?.shape)
    }

    /// The checkpoint's tensor called `weight`, as 32-bit floats.
    pub fn weight(&mut self, weight: &str) -> Result<Value> {
        if let Some(v) = self.loaded.get(weight) {
            return Ok(v.clone());
        }
        let t = self.weights.get(weight).with_context(|| format!("the checkpoint has no '{weight}'"))?;
        let (kind, width) = match t.dtype.as_str() {
            "F32" => (FLOAT, 4),
            "F16" => (10, 2),
            "BF16" => (16, 2),
            other => anyhow::bail!("'{weight}' has an unsupported type, {other}"),
        };
        ensure!(t.bytes == t.shape.iter().product::<usize>() as u64 * width, "'{weight}' has the wrong size");
        let mut p = Vec::new();
        t.shape.iter().for_each(|&d| put_int(&mut p, 1, d as i64));
        put_int(&mut p, 2, kind);
        put_text(&mut p, 8, weight);
        for (key, value) in [("location", t.file.clone()), ("offset", t.offset.to_string()), ("length", t.bytes.to_string())] {
            let mut entry = Vec::new();
            put_text(&mut entry, 1, key);
            put_text(&mut entry, 2, &value);
            put(&mut p, 13, 2, &entry);
        }
        put_int(&mut p, 14, 1);
        put(&mut self.initializers, 5, 2, &p);
        let value = if kind == FLOAT { weight.to_string() } else { self.op("Cast", &[weight], &[Attr::Int("to", FLOAT)]) };
        self.loaded.insert(weight.into(), value.clone());
        Ok(value)
    }

    /// The finished model: a float input and float outputs of the given names and shapes, each with the value it returns.
    pub fn finish(mut self, input: (&str, &[usize]), outputs: &[((&str, &[usize]), &str)]) -> Vec<u8> {
        for ((name, _), result) in outputs {
            let mut node = Vec::new();
            put_text(&mut node, 1, result);
            put_text(&mut node, 2, name);
            put_text(&mut node, 4, "Identity");
            put(&mut self.nodes, 1, 2, &node);
        }
        // ValueInfoProto: name = 1, type = 2; TypeProto: tensor_type = 1; its elem_type = 1, shape = 2, dim = 1, dim_value = 1.
        let info = |(name, dims): (&str, &[usize])| {
            let mut shape = Vec::new();
            for &d in dims {
                let mut dim = Vec::new();
                put_int(&mut dim, 1, d as i64);
                put(&mut shape, 1, 2, &dim);
            }
            let (mut tensor, mut kind, mut value) = (Vec::new(), Vec::new(), Vec::new());
            put_int(&mut tensor, 1, FLOAT);
            put(&mut tensor, 2, 2, &shape);
            put(&mut kind, 1, 2, &tensor);
            put_text(&mut value, 1, name);
            put(&mut value, 2, 2, &kind);
            value
        };
        // GraphProto: node = 1, name = 2, initializer = 5, input = 11, output = 12.
        let mut graph = self.nodes;
        put_text(&mut graph, 2, "soloveyko");
        graph.extend(self.initializers);
        put(&mut graph, 11, 2, &info(input));
        for (output, _) in outputs {
            put(&mut graph, 12, 2, &info(*output));
        }
        // ModelProto: ir_version = 1, producer_name = 2, graph = 7, opset_import = 8 (version = 2).
        let mut model = Vec::new();
        put_int(&mut model, 1, 8);
        put_text(&mut model, 2, "soloveyko");
        put(&mut model, 7, 2, &graph);
        let mut opset = Vec::new();
        put_int(&mut opset, 2, 17);
        put(&mut model, 8, 2, &opset);
        model
    }
}
