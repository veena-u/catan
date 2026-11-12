//! Gumbel lookahead (Danihelka et al. 2022) over imagined deals of the hidden cards.
//!
//! Each root is the decision of one player. Its hidden cards are re-dealt into a few worlds, which share the
//! root's statistics; every simulation descends into one world's tree. Dice, steals and card draws are chance
//! nodes. Values are kept for every seat, and each player picks for itself (max-n), so 2 and 4 players work
//! alike. Offers never happen inside the lookahead: trading is left to the trade search.

use crate::buffer::parallel;
use crate::dev_card::DevCard;
use crate::observation::{observe, OBSERVATION_BYTES};
use crate::player::{Player, MAX_PLAYERS};
use crate::rng::Rng;
use crate::state::{Action, Actor, Phase, State, ACTIONS, MASK_WORDS};

const NONE: u32 = u32::MAX;
const OFFER: u16 = 234;
const VISIT_INIT: f32 = 50.0;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub simulations: u32,
    pub worlds: usize,
    pub considered: usize,
    pub noise: bool,
    /// How strongly a better Q-value outweighs the prior (mctx's 0.1).
    pub value_scale: f32,
    /// Stretch each node's Q-values to [0, 1] (mctx), or read them on the values' own scale of [-1, 1], so that
    /// moves of nearly equal value stay nearly equal.
    pub rescale: bool,
    /// Value a roll, steal or draw by every one of its outcomes at once, weighted by the engine's odds, instead of
    /// by the few a simulation happens to visit: the first simulation to reach it asks the network about them all,
    /// and on the way back up it passes on their weighted average. The luck the search sees is then its exact
    /// average, not a sample of it.
    pub exact: bool,
}

#[derive(Clone, Copy)]
pub struct Leaf {
    pub observation: [u8; OBSERVATION_BYTES],
    pub mask: [u64; MASK_WORDS],
    pub hidden: [[u8; 10]; MAX_PLAYERS - 1],
    /// Whether someone other than the root's player decides here, and in which imagined world: so the caller can
    /// play the opponents with other networks than the one searching.
    pub opponent: bool,
    pub world: u8,
}

pub struct Outcome {
    pub policy: [f32; ACTIONS],
    pub action: Option<u16>,
    pub value: f32,
}

#[derive(Clone, Copy)]
enum Kind {
    Decision(Player),
    Chance,
    Over(Player),
}

struct Node {
    state: State,
    kind: Kind,
    visits: u32,
    total: [f32; MAX_PLAYERS],
    raw: [f32; MAX_PLAYERS],
    first: u32,
    count: u32,
    expanded: bool,
    /// A chance node whose every outcome has been valued (with `Config::exact`).
    exact: bool,
}

#[derive(Clone, Copy)]
struct Edge {
    code: u16,
    weight: f32,
    child: u32,
}

enum Pending {
    Root,
    Node(u32),
    /// Every outcome of a chance node (and of a chance node right after it) that the network has to value.
    Outcomes(u32, Vec<u32>),
}

/// How many chance nodes in a row an exact expansion goes through (a roll, then the forced turns after it, then the
/// next roll); deeper chance is visited one outcome at a time.
const EXACT_DEPTH: usize = 2;

struct Tree {
    value_scale: f32,
    rescale: bool,
    exact: bool,
    simulations: u32,
    considered: usize,
    noise: bool,
    observer: Player,
    root: State,
    worlds: Vec<State>,
    searchable: bool,
    expanded: bool,
    actions: Vec<u16>,
    logits: Vec<f32>,
    gumbel: Vec<f32>,
    visits: Vec<u32>,
    total: Vec<[f32; MAX_PLAYERS]>,
    raw: [f32; MAX_PLAYERS],
    prior: Vec<(u16, f32)>,
    offer: f32,
    schedule: Vec<u32>,
    subtrees: Vec<u32>,
    world_visits: Vec<u32>,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    path: Vec<u32>,
    branch: (usize, usize),
    /// Simulations waiting for the network, each with its path and root branch. Within one sweep of sequential
    /// halving every considered move gets one simulation into its own subtrees, so a whole sweep can wait at once.
    pending: Vec<(Pending, Vec<u32>, (usize, usize))>,
    /// Per root move, simulations into it that are waiting for the network, and per move and world.
    inflight: Vec<u32>,
    inflight_slots: Vec<u32>,
    /// Per simulation, the sequential-halving phase it belongs to (how many moves are still considered).
    phases: Vec<u32>,
    done: u32,
    rng: Rng,
}

pub struct Search {
    trees: Vec<Tree>,
    config: Config,
    waiting: Vec<usize>,
}

impl Search {
    pub fn new(roots: &[State], config: Config, seed: u64) -> Search {
        let mut seeds = Rng::new(seed);
        let rngs: Vec<Rng> = roots.iter().map(|_| seeds.fork()).collect();
        let mut trees: Vec<Option<Tree>> = roots.iter().map(|_| None).collect();
        let mut work: Vec<(State, Rng)> = roots.iter().copied().zip(rngs).collect();
        parallel(&mut work, &mut trees, |work, trees, _| {
            for ((root, rng), tree) in work.iter_mut().zip(trees) {
                *tree = Some(Tree::new(*root, &config, rng.clone()));
            }
        });
        Search { trees: trees.into_iter().map(|t| t.expect("every root planted")).collect(), config, waiting: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// The next position of every root that needs the network, in root order.
    pub fn leaves(&mut self) -> Vec<(usize, Leaf)> {
        assert!(self.waiting.is_empty(), "the last leaves were not expanded");
        let config = self.config;
        let mut found: Vec<Vec<Leaf>> = vec![Vec::new(); self.trees.len()];
        parallel(&mut self.trees, &mut found, |trees, found, _| {
            for (tree, slot) in trees.iter_mut().zip(found) {
                *slot = tree.next_leaves(&config);
            }
        });
        let leaves: Vec<(usize, Leaf)> = found.into_iter().enumerate().flat_map(|(i, ls)| ls.into_iter().map(move |l| (i, l))).collect();
        self.waiting = leaves.iter().map(|&(i, _)| i).collect();
        leaves
    }

    /// The network's log-probabilities and values (seat 0 is the player to act) for the last leaves.
    pub fn expand(&mut self, log_probs: &[[f32; ACTIONS]], values: &[[f32; MAX_PLAYERS]]) {
        assert!(log_probs.len() == self.waiting.len() && values.len() == self.waiting.len(), "one evaluation per leaf");
        let waiting = std::mem::take(&mut self.waiting);
        // Each waiting tree takes its own run of rows: one for a decision, every outcome's for a chance node.
        let mut chosen: Vec<&mut Tree> = Vec::new();
        let mut inputs: Vec<(Vec<&[f32; ACTIONS]>, Vec<&[f32; MAX_PLAYERS]>)> = Vec::new();
        let mut row = 0;
        for (i, tree) in self.trees.iter_mut().enumerate() {
            let rows = waiting[row..].iter().take_while(|&&w| w == i).count();
            if rows > 0 {
                inputs.push((log_probs[row..row + rows].iter().collect(), values[row..row + rows].iter().collect()));
                chosen.push(tree);
                row += rows;
            }
        }
        parallel(&mut chosen, &mut inputs, |trees, inputs, _| {
            for (tree, (log_probs, values)) in trees.iter_mut().zip(inputs.iter()) {
                tree.expand(log_probs, values);
            }
        });
    }

    pub fn outcome(&self, root: usize) -> Outcome {
        self.trees[root].outcome()
    }

    /// A searched root's moves with their visits and the root player's mean value through each (None where a move
    /// was not visited), and the network's own value of the root: everything an improved policy is made from, for
    /// building training targets after the fact. None where the root was not searched.
    pub fn root_stats(&self, root: usize) -> Option<(Vec<u16>, Vec<u32>, Vec<Option<f32>>, f32)> {
        let tree = &self.trees[root];
        (tree.expanded && tree.searchable && tree.done > 0)
            .then(|| (tree.actions.clone(), tree.visits.clone(), tree.root_q(), tree.raw[tree.observer.index()]))
    }

    pub fn visits(&self, root: usize) -> u32 {
        self.trees[root].done
    }
}

impl Tree {
    fn new(root: State, config: &Config, mut rng: Rng) -> Tree {
        let Some(Actor::Player(observer)) = root.actor() else { panic!("a search starts at a player's decision") };
        let trading = matches!(root.phase(), Phase::Draft { .. } | Phase::Respond { .. } | Phase::Confirm { .. });
        let actions: Vec<u16> = root.legal_actions().iter().map(Action::index).filter(|&c| c != OFFER).collect();
        let searchable = !trading && actions.len() >= 2 && config.simulations > 0 && config.worlds > 0;
        let worlds = if searchable { (0..config.worlds).map(|_| root.sample_hidden(observer, &mut rng)).collect() } else { Vec::new() };
        Tree {
            value_scale: config.value_scale,
            rescale: config.rescale,
            exact: config.exact,
            simulations: config.simulations,
            considered: config.considered,
            noise: config.noise,
            observer,
            root,
            worlds,
            searchable,
            expanded: false,
            actions,
            logits: Vec::new(),
            gumbel: Vec::new(),
            visits: Vec::new(),
            total: Vec::new(),
            raw: [0.0; MAX_PLAYERS],
            prior: Vec::new(),
            offer: 0.0,
            schedule: Vec::new(),
            subtrees: Vec::new(),
            world_visits: Vec::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            path: Vec::new(),
            branch: (0, 0),
            pending: Vec::new(),
            inflight: Vec::new(),
            inflight_slots: Vec::new(),
            phases: Vec::new(),
            done: 0,
            rng,
        }
    }

    fn next_leaves(&mut self, config: &Config) -> Vec<Leaf> {
        assert!(self.pending.is_empty(), "a leaf is still waiting for the network");
        if !self.expanded {
            self.pending.push((Pending::Root, Vec::new(), (0, 0)));
            return vec![leaf(&self.root, self.observer)];
        }
        if !self.searchable {
            return Vec::new();
        }
        let mut leaves = Vec::new();
        let mut phase = None;
        let k = self.worlds.len();
        while self.done + self.inflight.iter().sum::<u32>() < config.simulations {
            // A round stays within one phase of sequential halving: which moves go on to the next is decided only
            // once every result of this one is in. Within a phase the moves are set, and each simulation of a move
            // goes to the world it has visited least, so they can all wait together until one would go back into a
            // world's tree that is still waiting.
            let a = self.choose_root();
            let now = self.phase_now();
            if phase.is_some_and(|p| p != now) {
                break;
            }
            phase = Some(now);
            let w = (0..k).min_by_key(|&w| self.world_visits[a * k + w] + self.inflight_slots[a * k + w]).expect("at least one world");
            if self.inflight_slots[a * k + w] > 0 {
                break;
            }
            match self.simulate(a, w) {
                Some(Pending::Node(id)) => {
                    leaves.push(self.decision_leaf(id));
                    self.wait(Pending::Node(id), a);
                }
                Some(Pending::Outcomes(id, children)) => {
                    leaves.extend(children.iter().map(|&c| self.decision_leaf(c)));
                    self.wait(Pending::Outcomes(id, children), a);
                }
                _ => {}
            }
        }
        leaves
    }

    fn phase_now(&self) -> u32 {
        let simulation: u32 = self.visits.iter().sum::<u32>() + self.inflight.iter().sum::<u32>();
        self.phases[(simulation as usize).min(self.phases.len() - 1)]
    }

    fn wait(&mut self, pending: Pending, a: usize) {
        self.inflight[a] += 1;
        self.inflight_slots[self.branch.0 * self.worlds.len() + self.branch.1] += 1;
        self.pending.push((pending, std::mem::take(&mut self.path), self.branch));
    }

    fn decision_leaf(&self, id: u32) -> Leaf {
        let node = &self.nodes[id as usize];
        let Kind::Decision(actor) = node.kind else { unreachable!("only decisions wait for the network") };
        Leaf { opponent: actor != self.observer, world: self.branch.1 as u8, ..leaf(&node.state, actor) }
    }

    fn expand(&mut self, log_probs: &[&[f32; ACTIONS]], values: &[&[f32; MAX_PLAYERS]]) {
        assert!(!self.pending.is_empty(), "a leaf was waiting");
        let mut row = 0;
        for (pending, path, branch) in std::mem::take(&mut self.pending) {
            let rows = match &pending {
                Pending::Outcomes(_, children) => children.len(),
                _ => 1,
            };
            let (log_probs, values) = (&log_probs[row..row + rows], &values[row..row + rows]);
            row += rows;
            if let Pending::Root = pending {
                self.expand_root(&log_probs[0][..], &values[0][..]);
                continue;
            }
            self.path = path;
            self.branch = branch;
            self.inflight[branch.0] -= 1;
            self.inflight_slots[branch.0 * self.worlds.len() + branch.1] -= 1;
            match pending {
                Pending::Node(id) => {
                    self.open(id, &log_probs[0][..], &values[0][..]);
                    let raw = self.nodes[id as usize].raw;
                    self.backup(raw);
                }
                Pending::Outcomes(id, children) => {
                    for ((&child, lp), v) in children.iter().zip(log_probs).zip(values) {
                        self.open(child, &lp[..], &v[..]);
                    }
                    self.settle_exact(id, 0);
                    let value = self.expected(id);
                    self.backup(value);
                }
                Pending::Root => unreachable!(),
            }
        }
        assert_eq!(row, log_probs.len(), "one evaluation per waiting leaf");
    }

    fn players(&self) -> usize {
        self.root.players()
    }

    fn expand_root(&mut self, log_probs: &[f32], values: &[f32]) {
        self.raw = absolute(values, self.observer, self.players());
        self.prior = self.root.legal_actions().iter().map(|a| (a.index(), log_probs[usize::from(a.index())].exp())).collect();
        self.offer = self.prior.iter().find(|&&(c, _)| c == OFFER).map_or(0.0, |&(_, p)| p);
        self.logits = normalized(self.actions.iter().map(|&c| log_probs[usize::from(c)]).collect());
        let noise = self.noise;
        self.gumbel = (0..self.actions.len()).map(|_| if noise { gumbel(&mut self.rng) } else { 0.0 }).collect();
        let n = self.actions.len();
        self.visits = vec![0; n];
        self.inflight = vec![0; n];
        self.inflight_slots = vec![0; n * self.worlds.len()];
        self.total = vec![[0.0; MAX_PLAYERS]; n];
        self.subtrees = vec![NONE; n * self.worlds.len()];
        self.world_visits = vec![0; n * self.worlds.len()];
        self.expanded = true;
    }

    /// A decision node's moves and the network's value of it, without counting a visit.
    fn open(&mut self, id: u32, log_probs: &[f32], values: &[f32]) {
        let (state, kind) = {
            let node = &self.nodes[id as usize];
            (node.state, node.kind)
        };
        let Kind::Decision(actor) = kind else { unreachable!("only decisions wait for the network") };
        let codes: Vec<u16> = state.legal_actions().iter().map(Action::index).filter(|&c| c != OFFER).collect();
        let logits = normalized(codes.iter().map(|&c| log_probs[usize::from(c)]).collect());
        let first = self.edges.len() as u32;
        self.edges.extend(codes.iter().zip(&logits).map(|(&code, &weight)| Edge { code, weight, child: NONE }));
        let raw = absolute(values, actor, self.players());
        let node = &mut self.nodes[id as usize];
        node.first = first;
        node.count = codes.len() as u32;
        node.raw = raw;
        node.expanded = true;
    }

    /// Creates every outcome of a chance node (and of chance nodes right after it, `EXACT_DEPTH` deep), and lists
    /// the decisions among them that the network still has to value.
    fn spread(&mut self, id: u32, depth: usize, waiting: &mut Vec<u32>) {
        let node = &self.nodes[id as usize];
        let (first, count) = (node.first as usize, node.count as usize);
        for e in first..first + count {
            let child = self.child(id, e);
            match self.nodes[child as usize].kind {
                Kind::Decision(_) if !self.nodes[child as usize].expanded => waiting.push(child),
                Kind::Chance if depth + 1 < EXACT_DEPTH && !self.nodes[child as usize].exact => self.spread(child, depth + 1, waiting),
                _ => {}
            }
        }
    }

    /// Marks a chance node exact once every outcome has a value (deepest first).
    fn settle_exact(&mut self, id: u32, depth: usize) {
        let node = &self.nodes[id as usize];
        let (first, count) = (node.first as usize, node.count as usize);
        for e in first..first + count {
            let child = self.edges[e].child;
            if child != NONE && matches!(self.nodes[child as usize].kind, Kind::Chance) && depth + 1 < EXACT_DEPTH {
                self.settle_exact(child, depth + 1);
            }
        }
        // Chance past the depth limit is left out until a simulation reaches it and spreads it in turn.
        let known = (first..first + count).all(|e| {
            let child = self.edges[e].child;
            child != NONE && (self.estimate(child).is_some() || matches!(self.nodes[child as usize].kind, Kind::Chance))
        });
        self.nodes[id as usize].exact = known;
    }

    /// A node's current value for every seat: the average of what has come back through it, the network's value
    /// before any has, the result of a finished game, or for an exact chance node the weighted average of its outcomes.
    fn estimate(&self, id: u32) -> Option<[f32; MAX_PLAYERS]> {
        let node = &self.nodes[id as usize];
        match node.kind {
            Kind::Over(winner) => Some(terminal(winner, self.players())),
            Kind::Chance if node.exact => Some(self.expected(id)),
            _ if node.visits > 0 => Some(node.total.map(|t| t / node.visits as f32)),
            Kind::Decision(_) if node.expanded => Some(node.raw),
            _ => None,
        }
    }

    /// The odds-weighted average over a chance node's outcomes that have a value.
    fn expected(&self, id: u32) -> [f32; MAX_PLAYERS] {
        let node = &self.nodes[id as usize];
        let (mut sum, mut mass) = ([0.0; MAX_PLAYERS], 0.0);
        for edge in &self.edges[node.first as usize..(node.first + node.count) as usize] {
            if let Some(v) = (edge.child != NONE).then(|| self.estimate(edge.child)).flatten() {
                (0..MAX_PLAYERS).for_each(|s| sum[s] += edge.weight * v[s]);
                mass += edge.weight;
            }
        }
        sum.map(|s| if mass > 0.0 { s / mass } else { 0.0 })
    }

    fn simulate(&mut self, a: usize, w: usize) -> Option<Pending> {
        let k = self.worlds.len();
        self.branch = (a, w);
        self.path.clear();
        let slot = a * k + w;
        if self.subtrees[slot] == NONE {
            let mut state = self.worlds[w];
            state.apply(Action::from_index(self.actions[a]).expect("a legal action"));
            self.subtrees[slot] = self.add(state);
        }
        let mut id = self.subtrees[slot];
        loop {
            self.path.push(id);
            let node = &self.nodes[id as usize];
            match node.kind {
                Kind::Over(winner) => {
                    self.backup(terminal(winner, self.players()));
                    return None;
                }
                Kind::Decision(_) if !node.expanded => return Some(Pending::Node(id)),
                Kind::Decision(actor) => {
                    let e = self.interior(id, actor);
                    id = self.child(id, e);
                }
                Kind::Chance if self.exact && !node.exact => {
                    let mut waiting = Vec::new();
                    self.spread(id, 0, &mut waiting);
                    if waiting.is_empty() {
                        self.settle_exact(id, 0);
                        let value = self.expected(id);
                        self.backup(value);
                        return None;
                    }
                    return Some(Pending::Outcomes(id, waiting));
                }
                Kind::Chance => {
                    let e = self.chance(id);
                    id = self.child(id, e);
                }
            }
        }
    }

    fn add(&mut self, state: State) -> u32 {
        let kind = match state.actor() {
            Some(Actor::Player(p)) => Kind::Decision(p),
            Some(Actor::Chance) => Kind::Chance,
            None => Kind::Over(state.winner().expect("a finished game has a winner")),
        };
        let first = self.edges.len() as u32;
        let mut count = 0;
        if let Kind::Chance = kind {
            let chances = state.chances();
            let total = chances.total() as f32;
            for (i, &w) in chances.weights().iter().enumerate().filter(|&(_, &w)| w > 0) {
                self.edges.push(Edge { code: i as u16, weight: f32::from(w) / total, child: NONE });
                count += 1;
            }
        }
        let expanded = !matches!(kind, Kind::Decision(_));
        self.nodes.push(Node { state, kind, visits: 0, total: [0.0; MAX_PLAYERS], raw: [0.0; MAX_PLAYERS], first, count, expanded, exact: false });
        (self.nodes.len() - 1) as u32
    }

    fn child(&mut self, id: u32, e: usize) -> u32 {
        let edge = self.edges[e];
        if edge.child != NONE {
            return edge.child;
        }
        let node = &self.nodes[id as usize];
        let mut state = node.state;
        match node.kind {
            Kind::Chance => state.resolve(state.outcome(edge.code).expect("an outcome of this node")),
            _ => state.apply(Action::from_index(edge.code).expect("a legal action")),
        }
        let child = self.add(state);
        self.edges[e].child = child;
        child
    }

    fn edge_stats(&self, id: u32, seat: usize) -> (Vec<f32>, Vec<u32>, Vec<Option<f32>>) {
        let node = &self.nodes[id as usize];
        let edges = &self.edges[node.first as usize..(node.first + node.count) as usize];
        let weights = edges.iter().map(|e| e.weight).collect();
        let visits = edges.iter().map(|e| if e.child == NONE { 0 } else { self.nodes[e.child as usize].visits }).collect();
        let q = edges
            .iter()
            .map(|e| {
                let child = (e.child != NONE).then(|| &self.nodes[e.child as usize]);
                child.filter(|c| c.visits > 0).map(|c| c.total[seat] / c.visits as f32)
            })
            .collect();
        (weights, visits, q)
    }

    fn interior(&self, id: u32, actor: Player) -> usize {
        let seat = actor.index();
        let (logits, visits, q) = self.edge_stats(id, seat);
        let completed = self.completed(self.nodes[id as usize].raw[seat], &logits, &visits, &q);
        let probs = softmax(&logits.iter().zip(&completed).map(|(l, c)| l + c).collect::<Vec<_>>());
        let sum: u32 = visits.iter().sum();
        let best = argmax(probs.iter().zip(&visits).map(|(p, &n)| p - n as f32 / (1 + sum) as f32));
        self.nodes[id as usize].first as usize + best
    }

    fn chance(&self, id: u32) -> usize {
        let (probs, visits, _) = self.edge_stats(id, 0);
        let sum: u32 = visits.iter().sum();
        let best = argmax(probs.iter().zip(&visits).map(|(p, &n)| p - n as f32 / (1 + sum) as f32));
        self.nodes[id as usize].first as usize + best
    }

    fn root_q(&self) -> Vec<Option<f32>> {
        let seat = self.observer.index();
        self.visits.iter().zip(&self.total).map(|(&n, t)| (n > 0).then(|| t[seat] / n as f32)).collect()
    }

    fn choose_root(&mut self) -> usize {
        if self.schedule.is_empty() {
            let considered = self.considered.min(self.actions.len());
            (self.schedule, self.phases) = halving(considered, self.simulations);
        }
        // Waiting simulations count toward the schedule, but not toward the Q-values, which they have not brought back yet.
        let counted: Vec<u32> = self.visits.iter().zip(&self.inflight).map(|(v, f)| v + f).collect();
        let simulation: u32 = counted.iter().sum();
        let wanted = self.schedule[(simulation as usize).min(self.schedule.len() - 1)];
        let completed = self.completed(self.raw[self.observer.index()], &self.logits, &self.visits, &self.root_q());
        self.score(wanted, &completed, &counted)
    }

    fn score(&self, wanted: u32, completed: &[f32], visits: &[u32]) -> usize {
        let top = self.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        argmax((0..self.actions.len()).map(|i| {
            if visits[i] == wanted {
                (self.gumbel[i] + self.logits[i] - top + completed[i]).max(-1e9)
            } else {
                f32::NEG_INFINITY
            }
        }))
    }

    fn completed(&self, raw: f32, logits: &[f32], visits: &[u32], q: &[Option<f32>]) -> Vec<f32> {
        completed_q(raw, logits, visits, q, self.value_scale, self.rescale)
    }

    fn backup(&mut self, mut value: [f32; MAX_PLAYERS]) {
        for i in (0..self.path.len()).rev() {
            let id = self.path[i];
            // Above an exact chance node, what goes up is its outcomes' weighted average, not the one just visited.
            if self.nodes[id as usize].exact {
                value = self.expected(id);
            }
            let node = &mut self.nodes[id as usize];
            node.visits += 1;
            (0..MAX_PLAYERS).for_each(|s| node.total[s] += value[s]);
        }
        let (a, w) = self.branch;
        self.visits[a] += 1;
        (0..MAX_PLAYERS).for_each(|s| self.total[a][s] += value[s]);
        self.world_visits[a * self.worlds.len() + w] += 1;
        self.done += 1;
    }

    fn outcome(&self) -> Outcome {
        let mut policy = [0.0; ACTIONS];
        if !self.expanded {
            return Outcome { policy, action: None, value: 0.0 };
        }
        let seat = self.observer.index();
        if !self.searchable || self.done == 0 {
            for &(code, p) in &self.prior {
                policy[usize::from(code)] = p;
            }
            return Outcome { policy, action: None, value: self.raw[seat] };
        }
        let q = self.root_q();
        let completed = self.completed(self.raw[seat], &self.logits, &self.visits, &q);
        let improved = softmax(&self.logits.iter().zip(&completed).map(|(l, c)| l + c).collect::<Vec<_>>());
        for (&code, p) in self.actions.iter().zip(&improved) {
            policy[usize::from(code)] = p * (1.0 - self.offer);
        }
        policy[usize::from(OFFER)] += self.offer;
        let most = self.visits.iter().copied().max().unwrap_or(0);
        let best = self.score(most, &completed, &self.visits);
        Outcome { policy, action: Some(self.actions[best]), value: q[best].unwrap_or(self.raw[seat]) }
    }
}

fn leaf(state: &State, actor: Player) -> Leaf {
    let mut observation = [0; OBSERVATION_BYTES];
    observe(state, actor, &mut observation);
    let mut hidden = [[0; 10]; MAX_PLAYERS - 1];
    for (k, other) in state.others(actor).enumerate() {
        let (hand, aside) = (state.hand(other), state.set_aside(other));
        for r in 0..5 {
            hidden[k][r] = hand[r] + aside[r];
            hidden[k][5 + r] = state.dev_cards(other, DevCard::ALL[r]);
        }
    }
    Leaf { observation, mask: state.legal_actions().words(), hidden, opponent: false, world: 0 }
}

fn absolute(relative: &[f32], actor: Player, players: usize) -> [f32; MAX_PLAYERS] {
    let mut value = [0.0; MAX_PLAYERS];
    for (s, v) in value.iter_mut().enumerate().take(players) {
        *v = relative[(s + players - actor.index()) % players];
    }
    value
}

fn terminal(winner: Player, players: usize) -> [f32; MAX_PLAYERS] {
    let mut value = [0.0; MAX_PLAYERS];
    for (s, v) in value.iter_mut().enumerate().take(players) {
        *v = if s == winner.index() { 1.0 } else { -1.0 / (players - 1) as f32 };
    }
    value
}

fn normalized(logits: Vec<f32>) -> Vec<f32> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total = top + logits.iter().map(|l| (l - top).exp()).sum::<f32>().ln();
    logits.into_iter().map(|l| l - total).collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / total).collect()
}

fn argmax(scores: impl Iterator<Item = f32>) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (i, s) in scores.enumerate() {
        if s > best.1 {
            best = (i, s);
        }
    }
    best.0
}

fn gumbel(rng: &mut Rng) -> f32 {
    let u = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    -(-u.ln()).ln() as f32
}

/// Q-values completed by the mixed value, rescaled to [0, 1] and weighted by visits (mctx's
/// `qtransform_completed_by_mix_value`).
fn completed_q(raw: f32, logits: &[f32], visits: &[u32], q: &[Option<f32>], value_scale: f32, rescale: bool) -> Vec<f32> {
    let priors = softmax(logits);
    let sum: u32 = visits.iter().sum();
    let mixed = if sum == 0 {
        raw
    } else {
        let seen = || priors.iter().zip(q).filter_map(|(&p, q)| q.map(|q| (p.max(f32::MIN_POSITIVE), q)));
        let mass: f32 = seen().map(|(p, _)| p).sum();
        let weighted: f32 = seen().map(|(p, q)| p * q / mass).sum();
        (raw + sum as f32 * weighted) / (sum as f32 + 1.0)
    };
    let completed: Vec<f32> = q.iter().map(|q| q.unwrap_or(mixed)).collect();
    let low = completed.iter().copied().fold(f32::INFINITY, f32::min);
    let high = completed.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let most = visits.iter().copied().max().unwrap_or(0);
    let scale = (VISIT_INIT + most as f32) * value_scale;
    let unit = |c: f32| if rescale { (c - low) / (high - low).max(1e-8) } else { (c + 1.0) / 2.0 };
    completed.iter().map(|&c| unit(c) * scale).collect()
}

/// For each simulation, how many visits the root action it goes to must already have: sequential halving
/// (mctx's `get_sequence_of_considered_visits`).
pub fn considered_visits(considered: usize, simulations: u32) -> Vec<u32> {
    halving(considered, simulations).0
}

/// The sequence of `considered_visits`, and for each simulation its phase: how many moves are still considered.
fn halving(considered: usize, simulations: u32) -> (Vec<u32>, Vec<u32>) {
    if considered <= 1 {
        return ((0..simulations).collect(), vec![1; simulations as usize]);
    }
    let log2 = (considered as f64).log2().ceil() as u32;
    let (mut sequence, mut phases, mut visits, mut kept) = (Vec::new(), Vec::new(), vec![0u32; considered], considered);
    while sequence.len() < simulations as usize {
        let extra = (simulations / (log2 * kept as u32)).max(1);
        for _ in 0..extra {
            sequence.extend_from_slice(&visits[..kept]);
            phases.extend(std::iter::repeat(kept as u32).take(kept));
            visits[..kept].iter_mut().for_each(|v| *v += 1);
        }
        kept = (kept / 2).max(2);
    }
    sequence.truncate(simulations as usize);
    phases.truncate(simulations as usize);
    (sequence, phases)
}

#[cfg(test)]
mod tests;
