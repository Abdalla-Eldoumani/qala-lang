//! effects: what a function can do besides hand back a value.
//!
//! there are three. `io` prints or touches a file, `alloc` grows or shrinks an
//! array somebody else can see, and `panic` stops the program with `assert`. a
//! function that does none of them is `pure`.
//!
//! nobody has to write them down. the type checker lists the calls every
//! function makes (a [`Body`]), and [`Effects::work_out`] goes round that list
//! giving each function the effects of whatever it calls, until a whole round
//! changes nothing. effects travel one call up per round, so sixteen functions
//! that call each other in a line, with a `println` at the bottom, can take
//! sixteen rounds. it always ends: every round but the last gives some function
//! an effect it didn't have, and there are only three to give.
//!
//! a function that does write `is pure` or `is io` has made a promise, and
//! [`Effects::broken_promises`] checks each of its calls against it.
//!
//! functions can also be passed around, so their types carry effects too. that
//! is what [`Latent`] is for.

use crate::errors::QalaError;
use crate::span::Span;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt;

/// some of `io`, `alloc` and `panic`. the empty set is `pure`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EffectSet(u8);

/// every effect by itself, in the order they are always written.
const EACH: [(EffectSet, &str); 3] = [
    (EffectSet(0b001), "io"),
    (EffectSet(0b010), "alloc"),
    (EffectSet(0b100), "panic"),
];

impl EffectSet {
    pub const fn pure() -> Self {
        Self(0)
    }

    /// everything at once.
    pub const fn full() -> Self {
        Self(0b111)
    }

    pub const fn io() -> Self {
        EACH[0].0
    }

    pub const fn alloc() -> Self {
        EACH[1].0
    }

    pub const fn panic() -> Self {
        EACH[2].0
    }

    pub fn is_pure(self) -> bool {
        self.0 == 0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn is_subset_of(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// what `self` has and `other` doesn't.
    pub fn minus(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// the effects in this set, one by one.
    pub fn each(self) -> impl Iterator<Item = Self> {
        EACH.into_iter()
            .map(|(one, _)| one)
            .filter(move |one| one.is_subset_of(self))
    }

    /// `["io", "alloc"]`, or `["pure"]` for the empty set.
    pub fn names(self) -> Vec<&'static str> {
        if self.is_pure() {
            return vec!["pure"];
        }
        EACH.into_iter()
            .filter(|(one, _)| one.is_subset_of(self))
            .map(|(_, name)| name)
            .collect()
    }

    /// the way it is written after `is`: `io, alloc`.
    pub fn display(&self) -> String {
        self.names().join(", ")
    }
}

impl fmt::Display for EffectSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display())
    }
}

/// a function of the program by name: `area`, or `Circle.area` for a method.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FnKey {
    pub type_name: Option<String>,
    pub name: String,
}

impl fmt::Display for FnKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.type_name {
            Some(ty) => write!(f, "{ty}.{}", self.name),
            None => f.write_str(&self.name),
        }
    }
}

/// what calling something can do, as far as its type tells.
///
/// a type like `fn(i64) -> i64 is io` settles it. so does being a builtin. when
/// the value is one of the program's own functions, the type only remembers
/// which ones it might be, because what they do isn't known until every body
/// has been read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Latent {
    /// `None` when nobody said. that counts as every effect.
    pub known: Option<EffectSet>,
    pub of: BTreeSet<FnKey>,
}

impl Latent {
    pub fn known(effect: EffectSet) -> Self {
        Latent {
            known: Some(effect),
            of: BTreeSet::new(),
        }
    }

    pub fn unsaid() -> Self {
        Latent {
            known: None,
            of: BTreeSet::new(),
        }
    }

    pub fn function(key: FnKey) -> Self {
        Latent {
            known: Some(EffectSet::pure()),
            of: BTreeSet::from([key]),
        }
    }

    /// what a value that could be either of the two can do.
    pub fn or(&self, other: &Latent) -> Self {
        Latent {
            known: self.known.zip(other.known).map(|(a, b)| a.union(b)),
            of: self.of.union(&other.of).cloned().collect(),
        }
    }
}

/// one call inside a function.
#[derive(Debug, Clone)]
pub struct Call {
    /// the callee as the source spells it: `println`, `p.show`, `f`.
    pub name: String,
    pub span: Span,
    pub effect: Latent,
    /// the callee's type, when nobody wrote an effect on it. the error asks
    /// for one.
    pub unsaid: Option<String>,
}

/// a function, what it says after `is`, and every call it makes.
#[derive(Debug, Clone)]
pub struct Body {
    pub key: FnKey,
    pub span: Span,
    pub says: Option<EffectSet>,
    pub calls: Vec<Call>,
}

/// a function value going somewhere that limits what it may do, like a
/// parameter typed `fn(i64) -> i64 is pure`.
#[derive(Debug, Clone)]
pub struct Flow {
    pub name: String,
    pub span: Span,
    pub from: Latent,
    pub into: Latent,
    /// what sets the limit: `a function here`, or the interface's method.
    pub place: String,
    /// this is not about `name` itself, but about a function it will be called
    /// with.
    pub is_argument: bool,
}

/// every function of a program and what it does.
#[derive(Debug, Clone, Default)]
pub struct Effects {
    pub bodies: Vec<Body>,
    does: Vec<EffectSet>,
    index: HashMap<FnKey, usize>,
}

/// one link of the chain that brings an effect in: `call`, made inside `body`.
pub struct Step<'a> {
    pub body: &'a Body,
    pub call: &'a Call,
}

impl Effects {
    pub fn work_out(bodies: Vec<Body>) -> Self {
        let mut index = HashMap::new();
        for (i, body) in bodies.iter().enumerate() {
            index.entry(body.key.clone()).or_insert(i);
        }
        let mut effects = Effects {
            does: vec![EffectSet::pure(); bodies.len()],
            bodies,
            index,
        };
        loop {
            let mut changed = false;
            for i in 0..effects.bodies.len() {
                let now = effects.bodies[i]
                    .calls
                    .iter()
                    .fold(EffectSet::pure(), |all, call| {
                        all.union(effects.of(&call.effect))
                    });
                if now != effects.does[i] {
                    effects.does[i] = now;
                    changed = true;
                }
            }
            if !changed {
                return effects;
            }
        }
    }

    /// what the calls in a function's body add up to.
    pub fn does(&self, key: &FnKey) -> EffectSet {
        match self.index.get(key) {
            Some(&i) => self.does[i],
            None => EffectSet::full(),
        }
    }

    fn says(&self, key: &FnKey) -> Option<EffectSet> {
        self.index.get(key).and_then(|&i| self.bodies[i].says)
    }

    /// everything a call can do. a function counts for what it does and for
    /// what it says, so `fn save() is io {}` is io before anyone writes it.
    pub fn of(&self, latent: &Latent) -> EffectSet {
        let known = latent.known.unwrap_or(EffectSet::full());
        latent.of.iter().fold(known, |all, key| {
            all.union(self.does(key))
                .union(self.says(key).unwrap_or_default())
        })
    }

    /// like [`of`](Self::of), but a function that says what it does is taken at
    /// its word. if the word is wrong, the error belongs in that function and
    /// not in everyone who believed it.
    fn word(&self, latent: &Latent) -> EffectSet {
        let known = latent.known.unwrap_or(EffectSet::full());
        latent.of.iter().fold(known, |all, key| {
            all.union(self.says(key).unwrap_or(self.does(key)))
        })
    }

    /// the calls that do more than the function around them says.
    pub fn broken_promises(&self) -> Vec<QalaError> {
        let mut errors = Vec::new();
        for body in &self.bodies {
            let Some(says) = body.says else { continue };
            for call in &body.calls {
                let effect = self.word(&call.effect);
                if effect.is_subset_of(says) {
                    continue;
                }
                errors.push(match &call.unsaid {
                    Some(ty) => QalaError::UnknownEffect {
                        span: call.span,
                        caller: body.key.to_string(),
                        caller_effect: says,
                        callee: call.name.clone(),
                        callee_type: ty.clone(),
                    },
                    None => QalaError::EffectViolation {
                        span: call.span,
                        caller: body.key.to_string(),
                        caller_effect: says,
                        callee: call.name.clone(),
                        callee_effect: effect,
                        chain: self.chain(&call.name, &call.effect, effect.minus(says)),
                    },
                });
            }
        }
        errors
    }

    /// the function values that ended up somewhere they do too much for.
    pub fn misplaced(&self, flows: &[Flow]) -> Vec<QalaError> {
        flows
            .iter()
            .filter_map(|flow| {
                let does = self.word(&flow.from);
                let allowed = self.of(&flow.into);
                if does.is_subset_of(allowed) {
                    return None;
                }
                let mut chain = self.chain(&flow.name, &flow.from, does.minus(allowed));
                if flow.is_argument && !chain.is_empty() {
                    chain.remove(0);
                }
                Some(QalaError::EffectMismatch {
                    span: flow.span,
                    name: flow.name.clone(),
                    does: flow.from.known.map(|_| does),
                    place: flow.place.clone(),
                    is_argument: flow.is_argument,
                    allowed,
                    chain,
                })
            })
            .collect()
    }

    /// calls inside `comptime`, where only pure functions can run.
    pub fn impure(&self, calls: &[Call]) -> Vec<QalaError> {
        calls
            .iter()
            .filter(|call| !self.word(&call.effect).is_pure())
            .map(|call| QalaError::ComptimeEffectViolation {
                span: call.span,
                fn_name: call.name.clone(),
                effect: self.word(&call.effect),
            })
            .collect()
    }

    /// how `extra` gets into a call, by name: `helper`, `log`, `println`. empty
    /// when the callee is the cause itself.
    fn chain(&self, name: &str, latent: &Latent, extra: EffectSet) -> Vec<String> {
        let Some(effect) = extra.each().next() else {
            return Vec::new();
        };
        if latent.known.is_none_or(|known| effect.is_subset_of(known)) {
            return Vec::new();
        }
        let shortest = latent
            .of
            .iter()
            .filter(|key| effect.is_subset_of(self.says(key).unwrap_or(self.does(key))))
            .map(|key| {
                let mut names = vec![name.to_string()];
                if key.to_string() != name {
                    names.push(key.to_string());
                }
                if self.says(key).is_none() {
                    names.extend(self.why(key, effect).iter().map(|s| s.call.name.clone()));
                }
                names
            })
            .min_by_key(Vec::len);
        shortest.filter(|names| names.len() > 1).unwrap_or_default()
    }

    /// the shortest way from `key` down to the call that causes `effect`.
    /// empty when `key` doesn't have it.
    pub fn why(&self, key: &FnKey, effect: EffectSet) -> Vec<Step<'_>> {
        let Some(&start) = self.index.get(key) else {
            return Vec::new();
        };
        // the call each function was reached by, for walking back up.
        let mut reached: HashMap<usize, Option<(usize, usize)>> = HashMap::from([(start, None)]);
        let mut queue = VecDeque::from([start]);
        while let Some(at) = queue.pop_front() {
            for (n, call) in self.bodies[at].calls.iter().enumerate() {
                let brings = |set: EffectSet| effect.is_subset_of(set);
                let ends_here = brings(call.effect.known.unwrap_or(EffectSet::full()))
                    || call.effect.of.iter().any(|key| {
                        !brings(self.does(key)) && brings(self.says(key).unwrap_or_default())
                    });
                if ends_here {
                    let mut steps = Vec::new();
                    let mut link = Some((at, n));
                    while let Some((body, call)) = link {
                        let body = &self.bodies[body];
                        steps.push(Step {
                            body,
                            call: &body.calls[call],
                        });
                        link = reached[&self.index[&body.key]];
                    }
                    steps.reverse();
                    return steps;
                }
                for next in call.effect.of.iter().filter_map(|key| self.index.get(key)) {
                    if brings(self.does[*next]) && !reached.contains_key(next) {
                        reached.insert(*next, Some((at, n)));
                        queue.push_back(*next);
                    }
                }
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &str) -> FnKey {
        FnKey {
            type_name: None,
            name: name.to_string(),
        }
    }

    /// a function whose calls are the named functions, or `println`.
    fn body(name: &str, says: Option<EffectSet>, calls: &[&str]) -> Body {
        Body {
            key: key(name),
            span: Span::new(0, 0),
            says,
            calls: calls
                .iter()
                .map(|callee| Call {
                    name: callee.to_string(),
                    span: Span::new(0, 0),
                    effect: match *callee {
                        "println" => Latent::known(EffectSet::io()),
                        other => Latent::function(key(other)),
                    },
                    unsaid: None,
                })
                .collect(),
        }
    }

    #[test]
    fn effects_are_written_in_one_order() {
        let set = EffectSet::panic().union(EffectSet::io());
        assert_eq!(set.display(), "io, panic");
        assert_eq!(EffectSet::pure().display(), "pure");
    }

    #[test]
    fn an_effect_climbs_a_chain_of_any_length() {
        // callers first, so every round moves the effect up by one function.
        let mut bodies: Vec<Body> = (0..200)
            .map(|i| body(&format!("f{i}"), None, &[&format!("f{}", i + 1)]))
            .collect();
        bodies.push(body("f200", None, &["println"]));
        let effects = Effects::work_out(bodies);
        assert_eq!(effects.does(&key("f0")), EffectSet::io());
        assert_eq!(effects.why(&key("f0"), EffectSet::io()).len(), 201);
    }

    #[test]
    fn functions_that_call_each_other_share_effects() {
        let effects = Effects::work_out(vec![
            body("even", None, &["odd"]),
            body("odd", None, &["even", "println"]),
            body("alone", None, &["alone"]),
        ]);
        assert_eq!(effects.does(&key("even")), EffectSet::io());
        assert_eq!(effects.does(&key("alone")), EffectSet::pure());
    }

    #[test]
    fn why_takes_the_shortest_way_down() {
        let effects = Effects::work_out(vec![
            body("top", None, &["long", "short"]),
            body("long", None, &["middle"]),
            body("middle", None, &["println"]),
            body("short", None, &["println"]),
        ]);
        let steps = effects.why(&key("top"), EffectSet::io());
        let names: Vec<&str> = steps.iter().map(|s| s.call.name.as_str()).collect();
        assert_eq!(names, ["short", "println"]);
        assert!(effects.why(&key("top"), EffectSet::alloc()).is_empty());
    }

    #[test]
    fn a_wrong_promise_is_reported_where_it_is_made() {
        let effects = Effects::work_out(vec![
            body("believer", Some(EffectSet::pure()), &["liar"]),
            body("liar", Some(EffectSet::pure()), &["println"]),
        ]);
        let errors = effects.broken_promises();
        assert_eq!(errors.len(), 1);
        assert_eq!(
            errors[0].message(),
            "pure function `liar` calls io function `println`"
        );
        assert_eq!(effects.does(&key("believer")), EffectSet::io());
    }
}
