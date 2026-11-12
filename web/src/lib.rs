//! The engine for the browser: one game at a time, behind a plain C interface. JavaScript passes numbers in and
//! reads results out of one shared buffer (`buffer()`), mirroring the `catan.Game` the Python viewer uses.

use catan::board::Board;
use catan::observation::{OBSERVATION_BYTES, PHASE_AT, observe};

/// The current player's seat, as seen from seat 0 (so its absolute seat).
const CURRENT_AT: usize = 294;
use catan::player::Player;
use catan::rng::Rng;
use catan::state::{ACTIONS, Action, Actor, Phase, Rules, State};

struct Game {
    state: State,
    rng: Rng,
    history: Vec<(i8, u8, u16, u8)>,
}

static mut GAME: Option<Game> = None;
static mut BUFFER: [u8; 4096] = [0; 4096];

#[allow(static_mut_refs)]
fn game() -> &'static mut Game {
    unsafe { GAME.as_mut().expect("a game was started") }
}

#[allow(static_mut_refs)]
fn out() -> &'static mut [u8; 4096] {
    unsafe { &mut BUFFER }
}

#[unsafe(no_mangle)]
pub extern "C" fn buffer() -> *const u8 {
    out().as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn observation_bytes() -> u32 {
    OBSERVATION_BYTES as u32
}

/// Starts a game. The seed comes in two 32-bit halves.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn new_game(seed_lo: u32, seed_hi: u32, players: u32, points: u32, discard_limit: u32, friendly_robber: u32,
                           balanced_dice: u32, trading: u32, turn_budget: u32) -> i32 {
    let seed = u64::from(seed_hi) << 32 | u64::from(seed_lo);
    let rules = Rules {
        points: points as u8, discard_limit: discard_limit as u8, friendly_robber: friendly_robber != 0,
        balanced_dice: balanced_dice != 0, trading: trading != 0, turn_budget: turn_budget as u8,
    };
    if rules.check().is_err() || !(2..=4).contains(&players) {
        return 0;
    }
    let state = State::with_rules(Board::random(&mut Rng::new(seed)), players as usize, rules);
    unsafe { GAME = Some(Game { state, rng: Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15), history: Vec::new() }) };
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn to_act() -> i32 {
    match game().state.actor() {
        Some(Actor::Player(p)) => p.index() as i32,
        _ => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn winner() -> i32 {
    game().state.winner().map_or(-1, |p| p.index() as i32)
}

/// The player to act's view, then one byte per action: whether it is legal. 0 if no player is to act.
#[unsafe(no_mangle)]
pub extern "C" fn observe_actor() -> i32 {
    let g = game();
    let Some(Actor::Player(player)) = g.state.actor() else { return 0 };
    let mut bytes = [0; OBSERVATION_BYTES];
    observe(&g.state, player, &mut bytes);
    let o = out();
    o[..OBSERVATION_BYTES].copy_from_slice(&bytes);
    let words = g.state.legal_actions().words();
    for i in 0..ACTIONS {
        o[OBSERVATION_BYTES + i] = (words[i / 64] >> (i % 64) & 1) as u8;
    }
    1
}

/// One seat's view.
#[unsafe(no_mangle)]
pub extern "C" fn observe_as(player: u32) -> i32 {
    let g = game();
    if player as usize >= g.state.players() {
        return 0;
    }
    let mut bytes = [0; OBSERVATION_BYTES];
    observe(&g.state, Player::new(player as usize), &mut bytes);
    out()[..OBSERVATION_BYTES].copy_from_slice(&bytes);
    1
}

fn play(code: u16) -> bool {
    let g = game();
    let actor = match g.state.actor() {
        Some(Actor::Player(p)) => p.index() as i8,
        _ => -1,
    };
    let mut seen = [0; OBSERVATION_BYTES];
    observe(&g.state, Player::First, &mut seen);
    if g.state.step(code).is_err() {
        return false;
    }
    // Whose turn it was: forced rolls and turn ends are played inside the engine, so a roll is told apart by this.
    g.history.push((actor, seen[PHASE_AT], code, seen[CURRENT_AT]));
    true
}

/// Plays a move; an offer or counter-offer also takes its deal (five counts, each give < 0 < ask, offset by 16),
/// whose cards are then added one at a time, as the Python binding does.
#[unsafe(no_mangle)]
pub extern "C" fn step(code: u32, has_deal: u32, d0: u32, d1: u32, d2: u32, d3: u32, d4: u32) -> i32 {
    let code = code as u16;
    if !play(code) {
        return 0;
    }
    if has_deal != 0 && matches!(Action::from_index(code), Some(Action::Offer | Action::Counter)) {
        let counts = [d0, d1, d2, d3, d4].map(|d| d as i32 - 16).map(|d| d as i8);
        let mut draft = game().state;
        for click in draft.finish_deal(counts) {
            if !play(click.index()) {
                return 0;
            }
        }
    }
    1
}

/// Plays chance (dice, steals, draws) until a player is to act.
#[unsafe(no_mangle)]
pub extern "C" fn settle() {
    loop {
        let g = game();
        if !matches!(g.state.actor(), Some(Actor::Chance)) {
            break;
        }
        let code = g.state.sample_outcome(&mut g.rng).index();
        play(code);
    }
}

/// The deal being drafted or answered: [kind (0 none, 1 offer, 2 counter), give ×5, get ×5, closed]; 0 if none.
#[unsafe(no_mangle)]
pub extern "C" fn draft() -> i32 {
    let o = out();
    let (kind, give, get, closed) = match game().state.phase() {
        Phase::Draft { deal } => (1, deal.give, deal.get, false),
        Phase::Respond { draft: Some(d), .. } => (2, d.give, d.get, false),
        Phase::Respond { closed: true, .. } => (0, [0; 5], [0; 5], true),
        _ => return 0,
    };
    o[0] = kind;
    o[1..6].copy_from_slice(&give);
    o[6..11].copy_from_slice(&get);
    o[11] = u8::from(closed);
    1
}

/// Deals already proposed this turn, five signed counts each (as i8). Returns how many.
#[unsafe(no_mangle)]
pub extern "C" fn forbidden() -> u32 {
    let deals = game().state.forbidden_deals();
    let o = out();
    for (i, d) in deals.iter().enumerate() {
        for r in 0..5 {
            o[5 * i + r] = d[r] as u8;
        }
    }
    deals.len() as u32
}

/// Legal moves as little-endian u16s. Returns how many.
#[unsafe(no_mangle)]
pub extern "C" fn legal() -> u32 {
    let codes: Vec<u16> = game().state.legal_actions().iter().map(Action::index).collect();
    let o = out();
    for (i, c) in codes.iter().enumerate() {
        o[2 * i..2 * i + 2].copy_from_slice(&c.to_le_bytes());
    }
    codes.len() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn history_len() -> u32 {
    game().history.len() as u32
}

/// History entries from `from`: [actor as i8, phase, code low, code high, current player] each. Returns how many were written.
#[unsafe(no_mangle)]
pub extern "C" fn history(from: u32) -> u32 {
    let h = &game().history;
    let o = out();
    let mut n = 0;
    for (actor, phase, code, current) in h.iter().skip(from as usize).take(800) {
        let at = 5 * n;
        o[at] = *actor as u8;
        o[at + 1] = *phase;
        o[at + 2..at + 4].copy_from_slice(&code.to_le_bytes());
        o[at + 4] = *current;
        n += 1;
    }
    n as u32
}
