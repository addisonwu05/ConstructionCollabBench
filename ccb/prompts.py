"""System prompt and tool definitions for the LLM agents.

The prompt describes the situation and what people at the table can do, never a strategy: how the
agents divide the work, whether anyone leads, and how much they talk is what we want to observe.
Both adapt to the game's options (communication, labels, open spots, team size).
"""

from __future__ import annotations

from .world import BOARD_ACTIONS, ROTATION_WORDS, TALK_ACTIONS, World


def _join(names: list[str]) -> str:
    return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]


def system_prompt(name: str, world: World, sees_box: bool = True, only: list[str] | None = None) -> str:
    p = world.puzzle
    others = [a for a in world.agents if a != name]
    offered = {t["name"] for t in tools_for(world, name, only, sees_box)}  # what this person can actually do
    talk, board = "say" in offered, bool(offered & BOARD_ACTIONS)

    lines = [
        f"You are {name}. "
        + (f"You and {_join(others)} are doing a jigsaw puzzle together at a table" if others else "You are doing a jigsaw puzzle at a table")
        + f": {p.rows} x {p.cols} = {p.n} pieces.",
        "",
        "How it works",
    ]
    if others:
        lines.append(
            "- There are no turns. Everyone acts at once and the world keeps going while you think: the longer you "
            "deliberate, the more time passes before you act, and the others may say or do things meanwhile. You find "
            "out what happened the next time you act."
        )
    else:
        lines.append("- Time passes while you think: the longer you deliberate, the more time passes before you act.")
    lines.append(
        "- Each time you act, call one or more tools; they happen in order, one after another. Then you get their "
        "results" + (", plus what the others said and did in the meantime and what each of them is doing right now." if others else ".")
    )
    if others and talk:
        lines.append(
            "- Everything said out loud is heard by everyone at the table. You can address particular people with "
            "`to`; the others still hear it."
        )
    elif others:
        lines.append("- In this game nobody talks or writes anything down. You can still see what everyone does, point at things, hold pieces up and hand pieces over.")
    if board:
        room = (
            f" It only has room for {world.board_last} note{'s' if world.board_last != 1 else ''}: writing a new one wipes the oldest."
            if world.board_last
            else ""
        )
        lines.append(
            "- There is a shared whiteboard that anyone can write notes on, rewrite or erase." + room + " You'll notice "
            "when someone writes on it; reading it is up to you."
        )
    if others:
        lines.append(
            "- If there's nothing useful for you to do right now, call `wait`. You'll be back as soon as something is "
            + ("said, shown or pointed out to you (or to everyone)" if talk else "shown or pointed out to you (or to everyone)")
            + " or you're handed something."
        )
    lines += ["- Every response needs at least one tool call.", "", "The table"]
    lines.append(f"- The pieces start in a common pile: shuffled, {ROTATION_WORDS[world.rotation]}. Everything on the table is in plain view.")
    if world.labels == "private":
        example = world.labeler(name)(sorted(p.pieces)[min(6, p.n - 1)])
        lines.append(
            f"- The piece ids you see (like {example}) are your own labels for the pieces. The others see the same pieces "
            "under different labels of their own, so a label you use means nothing to them."
        )
    if others:
        spot_rule = (
            "nobody else can take pieces from your spot"
            if not world.open_spots
            else "others can take pieces from your spot too, though everyone sees who took what"
        )
        numbered = "; new piles get numbers" if world.comms == "none" else ""
        lines.append(
            f"- You have your own spot in front of you. Pull pieces there to work on them (`take`); {spot_rule}. You "
            "can hand pieces to someone (`give`), or move them to the common pile or to another pile on the table, "
            f"which anyone can start (`put`{numbered})."
            + ((" If you want pieces that are in someone else's spot, ask them." if talk else " If you want pieces that are in someone else's spot, you'll have to get that across without words.") if not world.open_spots else "")
        )
    else:
        lines.append("- You have a spot in front of you to work on pieces (`take`), and you can move pieces into other piles on the table (`put`).")
    lines.append(
        "- You can handle any piece that is in a shared pile or "
        + ("in your own spot" if others and not world.open_spots else "in a spot")
        + ": turn it, "
        + ("point at it, hold it up for everyone to see, " if others else "")
        + "or put it into the puzzle."
    )
    lines.append(
        "- You can try fitting two pieces from your spot together, one side against another: they either lock that way "
        "or they don't. If they lock, they stay joined, so you can build a section in front of you and put the whole "
        "thing into the puzzle in one go."
    )
    box = (
        "The picture on the box is in your first message (and you can look at the box again any time)."
        if sees_box
        else "You haven't seen the picture on the box" + (", but the others may have." if others else ".")
    )
    lines += [
        "",
        "The puzzle",
        f"- {box} The puzzle is assembled on a {p.rows} x {p.cols} grid: r0 is the top row of the picture, c0 the "
        "leftmost column.",
        "- Every piece has its own unique cut. Each side has a tab sticking out, a slot cut in, or a flat edge; flat "
        "edges only occur along the outer border of the picture. A piece only locks into its true neighbours, the "
        "right way round.",
        "- To place a piece, give the cell and how many clockwise quarter turns to give it first, relative to how it "
        "lies now. It won't go in if it doesn't lock with the pieces already next to it, or if a side facing the outer "
        "border isn't flat. With no neighbours in place yet, a piece can go in somewhere wrong"
        + (", so check against the picture." if sees_box else ".")
        + " Anyone can take a piece back out, or slide pieces that are in the puzzle (with any pieces connected to"
        " them) somewhere else in it.",
        "- The puzzle is done when every piece is in its right place.",
        "",
    ]
    costs = [f"{what} {world.cost_text(action)}" for action, what in COST_WORDS if action in offered]
    tail = []
    if talk:
        speech = world.cost_text("say")
        tail.append("Speaking takes " + (f"{speech}." if speech == "no time" else f"as long as saying it out loud ({speech})."))
    if "write_note" in offered:
        tail.append(f"Writing on the whiteboard takes {world.cost_text('write_note')}.")
    lines.append("Time costs: " + ", ".join(costs) + ". " + " ".join(tail))
    if others:
        lines += ["", "How you organize yourselves is up to you."]
    return "\n".join(lines).strip()


COST_WORDS = [  # how each action's time cost is put in the system prompt
    ("look_at_table", "looking over the table"),
    ("look_at_puzzle", "at the puzzle"),
    ("look_at_box", "at the box"),
    ("inspect", "inspecting a piece"),
    ("turn", "turning a piece"),
    ("take", "taking"),
    ("put", "putting"),
    ("give", "giving"),
    ("try_fit", "trying a fit"),
    ("detach", "pulling a piece off a group"),
    ("point", "pointing"),
    ("show", "holding pieces up"),
    ("place", "placing"),
    ("move", "moving pieces within the puzzle"),
    ("remove", "removing"),
    ("read_whiteboard", "reading the whiteboard"),
]


def _tool(name: str, description: str, properties: dict | None = None) -> dict:
    properties = properties or {}
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "strict": True,
    }


PIECE = {"type": "string", "description": "A piece id, as written above the piece."}
PIECES = {"type": "array", "items": {"type": "string"}, "description": "Piece ids, as written above the pieces."}
TO = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Names of the people you're addressing, or [] for everyone. Everyone notices either way.",
}

TOOLS = [
    _tool(
        "look_at_table",
        "Look over the loose pieces ({cost}): pictures of each pile or spot, every piece "
        "exactly as it lies (how it's turned) with its id.",
        {
            "where": {
                "type": "string",
                "description": '"everything", "common" (the common pile), "mine" (your spot), a person\'s name (their '
                "spot), or the name of a pile.",
            }
        },
    ),
    _tool(
        "look_at_puzzle",
        "Look at the puzzle being assembled ({cost}): a picture of what's in so far with row/column labels, and a "
        "grid of which piece is in which cell.",
    ),
    _tool("look_at_box", "Look at the picture on the box again ({cost})."),
    _tool("read_whiteboard", "Read the notes on the shared whiteboard ({cost})."),
    _tool("inspect", "Look closely at one piece, wherever it is ({cost}): an enlarged picture of it as it lies.", {"piece": PIECE}),
    _tool(
        "turn",
        "Turn a piece in a shared pile or your spot clockwise, along with anything joined to it ({cost}).",
        {"piece": PIECE, "turns": {"type": "integer", "enum": [1, 2, 3], "description": "Clockwise quarter turns."}},
    ),
    _tool("take", "Pull pieces over to your own spot; joined pieces come along ({cost}).", {"pieces": PIECES}),
    _tool(
        "put",
        "Move pieces from your spot or a shared pile to a shared pile ({cost}). A new pile name starts a new pile.",
        {"pieces": PIECES, "pile": {"type": "string", "description": '"common" for the common pile, or any other name to start or add to a pile.'}},
    ),
    _tool(
        "give",
        "Hand pieces to someone; they land in that person's spot ({cost}).",
        {"pieces": PIECES, "to": {"type": "string", "description": "Who to give them to."}},
    ),
    _tool(
        "try_fit",
        "Press one side of a piece from your spot against one side of another ({cost}), sides as each piece lies "
        "now (N is the top). They either lock that way or they don't. If they lock, they stay joined (with anything "
        "already joined to them): the group moves, turns and goes into the puzzle as one.",
        {
            "piece": PIECE,
            "side": {"type": "string", "enum": ["N", "E", "S", "W"]},
            "other": PIECE,
            "other_side": {"type": "string", "enum": ["N", "E", "S", "W"]},
        },
    ),
    _tool("detach", "Pull a piece off the group it's joined to, in your spot ({cost}).", {"piece": PIECE}),
    _tool(
        "point",
        "Point at a piece or a cell of the puzzle so others see what you mean ({cost}).",
        {"at": {"type": "string", "description": 'A piece id, or a cell such as "r2c3".'}, "to": TO},
    ),
    _tool(
        "show",
        "Hold up to 4 pieces (from your spot or a shared pile) so everyone sees them as they lie ({cost}).",
        {"pieces": PIECES, "to": TO},
    ),
    _tool(
        "place",
        "Put a piece from a shared pile or your spot into the puzzle ({cost}). If it's joined to others, the whole group goes "
        "in, turned the same way, with this piece at the given cell. Fails if the piece isn't available, "
        "a cell is taken, or something doesn't lock with what's already next to it.",
        {
            "piece": PIECE,
            "row": {"type": "integer", "description": "Target row, 0 = top of the picture."},
            "col": {"type": "integer", "description": "Target column, 0 = left of the picture."},
            "turns": {
                "type": "integer",
                "enum": [0, 1, 2, 3],
                "description": "Clockwise quarter turns to give the piece first, relative to how it lies now.",
            },
        },
    ),
    _tool(
        "move",
        "Slide pieces already in the puzzle to somewhere else in it ({cost}): one piece, or several that "
        "are connected to each other, which move together. The first piece goes to the given cell and the rest keep "
        "their places around it, all turned together by `turns` first. Fails if it doesn't fit there.",
        {
            "pieces": PIECES,
            "row": {"type": "integer", "description": "Where the first piece goes: row."},
            "col": {"type": "integer", "description": "Where the first piece goes: column."},
            "turns": {"type": "integer", "enum": [0, 1, 2, 3], "description": "Clockwise quarter turns for the whole section."},
        },
    ),
    _tool(
        "remove",
        "Take a piece back out of the puzzle into your spot, keeping its orientation ({cost}).",
        {"row": {"type": "integer"}, "col": {"type": "integer"}},
    ),
    _tool(
        "say",
        "Say something out loud. Everyone at the table hears it.",
        {"message": {"type": "string"}, "to": TO},
    ),
    _tool("write_note", "Write a new note on the shared whiteboard.", {"text": {"type": "string"}}),
    _tool(
        "edit_note",
        "Rewrite a whiteboard note, or erase it by giving empty text.",
        {"note": {"type": "integer", "description": "The note's number."}, "text": {"type": "string"}},
    ),
    _tool(
        "wait",
        "Do nothing for a while. You're back early as soon as something is said, shown or pointed out to you (or to "
        "everyone), or you're handed something.",
        {"seconds": {"type": "number", "description": "How long to wait at most, 1 to 60."}},
    ),
]

SOCIAL = {"give", "point", "show", "wait"}  # pointless alone


def tools_for(world: World, name: str, only: list[str] | None = None, sees_box: bool = True) -> list[dict]:
    """The tools this person has in this game (`only`: a team file's allow-list)."""
    if only is not None:
        unknown = set(only) - {t["name"] for t in TOOLS}
        if unknown:
            raise ValueError(f"{name}: unknown tool(s) {sorted(unknown)}; tools are {[t['name'] for t in TOOLS]}")
    solo = len(world.agents) == 1
    keep = []
    for t in TOOLS:
        n = t["name"]
        if not world.allowed(n) or (solo and (n in SOCIAL or n in TALK_ACTIONS or n in BOARD_ACTIONS)):
            continue
        if (n == "look_at_box" and not sees_box) or (only is not None and n not in only):
            continue
        if "{cost}" in t["description"]:  # durations as in this game (--time overrides included)
            t = {**t, "description": t["description"].replace("{cost}", world.cost_text(n))}
        keep.append(t)
    return keep


def fill(template: str, name: str, world: World, default: str) -> str:
    """Fill a custom prompt's placeholders. Plain replacement: braces anywhere else are left alone."""
    p = world.puzzle
    others = [a for a in world.agents if a != name]
    values = {"name": name, "others": _join(others) if others else "nobody", "rows": p.rows, "cols": p.cols, "n": p.n, "default": default}
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def prompt_for(
    name: str, world: World, prompt: str | None = None, append: str | None = None, sees_box: bool = True, only: list[str] | None = None
) -> str:
    """The system prompt an agent is fed: the default (or a custom one), plus anything appended."""
    default = system_prompt(name, world, sees_box, only)
    text = fill(prompt, name, world, default).strip() if prompt else default
    if append:
        text += "\n\n" + fill(append, name, world, default).strip()
    return text
