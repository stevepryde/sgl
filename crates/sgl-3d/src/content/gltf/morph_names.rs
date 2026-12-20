//! Optional glTF 2.0 §3.7.2.2 mesh.extras.targetNames. Other extras are
//! application data and must not invalidate the mesh or shift a binding.
use std::{borrow::Cow, fmt, sync::Arc};

use serde::{
    Deserialize, Deserializer,
    de::{Error, SeqAccess, Visitor},
};
use serde_json::value::RawValue;

use super::super::{asset::Result, load_budget::Budget};

pub(super) fn read(
    mesh: &gltf::Mesh<'_>,
    count: usize,
    budget: &mut Budget,
) -> Result<Vec<Arc<str>>> {
    let Some(names) = mesh
        .extras()
        .as_ref()
        .and_then(|json| parse(json.get(), count))
    else {
        return Ok(Vec::new());
    };
    for Name(name) in &names {
        budget
            .charge(name.len() as u64)
            .map_err(|error| format!("mesh {} morph target names: {error}", mesh.index()))?;
    }
    Ok(names
        .into_iter()
        .map(|Name(name)| Arc::from(name.as_ref()))
        .collect())
}

// Borrow unescaped names until the whole list is known to be valid and
// fits the budget. Only escaped strings need temporary decoded storage.
#[derive(Deserialize)]
struct Name<'a>(#[serde(borrow)] Cow<'a, str>);

fn parse(json: &str, count: usize) -> Option<Vec<Name<'_>>> {
    #[derive(Deserialize)]
    struct Extras<'a> {
        #[serde(borrow, rename = "targetNames")]
        names: &'a RawValue,
    }
    // Serde also accepts positional arrays for structs. Only an object
    // can carry this key.
    if !json.starts_with('{') {
        return None;
    }
    let extras: Extras<'_> = serde_json::from_str(json).ok()?;
    let mut list = serde_json::Deserializer::from_str(extras.names.get());
    list.deserialize_tuple(count, Names(count)).ok()
}

// Consume exactly the mesh's target count. serde_json rejects a trailing
// element without deserializing an arbitrarily long list into a Vec.
struct Names(usize);

impl<'de> Visitor<'de> for Names {
    type Value = Vec<Name<'de>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} morph target names", self.0)
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        (0..self.0)
            .map(|i| {
                seq.next_element()?
                    .ok_or_else(|| A::Error::invalid_length(i, &self))
            })
            .collect()
    }
}
