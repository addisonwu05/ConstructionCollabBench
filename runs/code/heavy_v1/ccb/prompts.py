"""System prompt and tool definitions for the LLM agents.

The prompt describes the situation and what people at the table can do, never a strategy: how the
agents divide the work, whether anyone leads, and how much they talk is what we want to observe.
Both adapt to the game's options (communication, labels, open spots, team size).
"""

from __future__ import annotations

from .world import BOARD_ACTIONS, ROTATION_WORDS, TALK_ACTIONS, World


def _join(names: list[str]) -> str:
    return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]


def _how_it_works(world, others: list[str], talk: bool, board: bool, things: str = "pieces") -> list[str]:
    """The rules of the table, the same whatever is on it: no turns, tools, talking, the whiteboard, waiting."""
    lines = []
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
        lines.append(f"- In this game nobody talks or writes anything down. You can still see what everyone does, point at things, hold {things} up and hand {things} over.")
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
    return lines + ["- Every response needs at least one tool call."]


def system_prompt(name: str, world: World, sees_box: bool = True, only: list[str] | None = None) -> str:
    if getattr(world, "game", "jigsaw") == "bricks":
        return brick_system_prompt(name, world, sees_box, only)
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
    lines += _how_it_works(world, others, talk, board)
    lines += ["", "The table"]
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

SOCIAL = {"give", "point", "show", "wait", "help"}  # pointless alone


def tools_for(world: World, name: str, only: list[str] | None = None, sees_box: bool = True) -> list[dict]:
    """The tools this person has in this game (`only`: a team file's allow-list)."""
    every = BRICK_TOOLS + getattr(world, "extra_tools", []) if getattr(world, "game", "jigsaw") == "bricks" else TOOLS
    if only is not None:
        unknown = set(only) - {t["name"] for t in every}
        if unknown:
            raise ValueError(f"{name}: unknown tool(s) {sorted(unknown)}; tools are {[t['name'] for t in every]}")
    solo = len(world.agents) == 1
    keep = []
    for t in every:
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
    others = [a for a in world.agents if a != name]
    values = {"name": name, "others": _join(others) if others else "nobody", "default": default}
    if getattr(world, "game", "jigsaw") == "bricks":
        values |= {"studs": world.model.studs, "rows": world.model.studs, "cols": world.model.studs, "n": len(world.model.bricks)}
    else:
        values |= {"rows": world.puzzle.rows, "cols": world.puzzle.cols, "n": world.puzzle.n}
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


# ---- the brick game ---------------------------------------------------------------------------------


def _a(n: int) -> str:
    return "an" if str(n).startswith("8") or n in (11, 18) else "a"


def brick_system_prompt(name: str, world, sees_box: bool = True, only: list[str] | None = None) -> str:
    """The jigsaw's prompt (system_prompt) with the brick table and the model in place of the pieces and the
    puzzle. Like it, it says what the situation is and what people can do, never how to go about it."""
    m = world.model
    others = [a for a in world.agents if a != name]
    offered = {t["name"] for t in tools_for(world, name, only, sees_box)}
    talk, board = "say" in offered, bool(offered & BOARD_ACTIONS)
    last = chr(64 + m.studs)

    lines = [
        f"You are {name}. "
        + (f"You and {_join(others)} are building a brick model together at a table" if others else "You are building a brick model at a table")
        + f": {len(m.bricks)} bricks on {_a(m.studs)} {m.studs} x {m.studs} baseplate.",
        "",
        "How it works",
    ]
    lines += _how_it_works(world, others, talk, board, things="bricks")
    lines += ["", "The table"]
    lines.append("- The bricks start in a common pile. Everything on the table is in plain view. The box held exactly the bricks the model takes, no spares.")
    lines.append(
        "- Bricks of one kind (the same size and colour) are all alike, so a kind goes by one id, the number under its "
        "picture in a pile, and a pile shows how many of each kind it holds: 3 ×10 is ten of brick 3. To take, put or "
        "give bricks, say which kinds and how many of each."
    )
    if world.labels == "private":
        example = world.labeler(name)(next(iter(world.kinds)))
        lines.append(
            f"- The brick ids you see (like {example}) are your own numbers for the kinds. The others see the same bricks "
            "under different numbers of their own, so a number you use means nothing to them."
        )
    if others:
        spot_rule = (
            "nobody else can take bricks from your spot"
            if not world.open_spots
            else "others can take bricks from your spot too, though everyone sees who took what"
        )
        numbered = "; new piles get numbers" if world.comms == "none" else ""
        lines.append(
            f"- You have your own spot in front of you. Pull bricks there to have them to hand (`take`); {spot_rule}. You "
            "can hand bricks to someone (`give`), or move them to the common pile or to another pile on the table, "
            f"which anyone can start (`put`{numbered})."
            + ((" If you want bricks that are in someone else's spot, ask them." if talk else " If you want bricks that are in someone else's spot, you'll have to get that across without words.") if not world.open_spots else "")
        )
    else:
        lines.append("- You have a spot in front of you to keep bricks to hand (`take`), and you can move bricks into other piles on the table (`put`).")
    lines.append(
        "- You can use any brick that is in a shared pile or "
        + ("in your own spot" if others and not world.open_spots else "in a spot")
        + ": put it on the model or on your plate"
        + (", point at it or hold it up for everyone to see." if others else ".")
    )
    box = (
        "The box is in your first message (and you can look at it again any time): the finished model from the front, "
        "from the back and from above."
        if sees_box
        else "You haven't seen the box" + (", but the others may have." if others else ".")
    )
    lines += [
        "",
        "The model",
        f"- {box} It's built on {_a(m.studs)} {m.studs} x {m.studs} baseplate whose studs are named like a chessboard: letters A to "
        f"{last} from left to right as seen from the front, and numbers 1 to {m.studs} from the front edge to the back. "
        "Layer 1 is on the baseplate, layer 2 on top of that, and so on.",
        "- To put a brick on, say the stud under its corner nearest A1 and which way it runs: turn 0, long side left to "
        "right (along the letters), or turn 1, long side front to back (along the numbers). It's pressed straight down "
        "and stops on the highest brick under any part of it, held by its studs even where it hangs out over a gap.",
        "- Nothing can be pushed in under a brick afterwards, so order matters: whatever goes under something that hangs "
        "out over it has to go in first.",
        "- Any brick snaps onto any studs, so nothing tells you whether a brick is where it should be"
        + (": check against the box." if sees_box else ".")
        + " Anyone can take a brick off the model, into their own spot, as long as nothing sits on it.",
        "- You also have a plate of your own in front of you, the size of the baseplate and with its studs named the same "
        "way, for building a section by itself: `place` and `remove` work on it the same way (on \"plate\"). Bricks joined "
        "to each other by their studs make a section, and a section moves whole: `attach` presses a section from your plate "
        "onto the model in one go (over the same studs, or shifted and turned), and it drops as one onto whatever is highest "
        "under any part of it; `lift` takes a whole section off the model onto your plate. Bricks that only stand side by "
        "side, with nothing joining them, are separate sections. "
        + ("Anyone can look at anyone's plate (`look_at_model`), as at the model." if others else "You can look at your plate as at the model (`look_at_model`)."),
        "- The model is done when it matches the box exactly: every place the box has a brick filled with the right "
        "colour, and nothing anywhere else. Bricks of one kind are interchangeable, and any bricks that fill the same "
        "places with the same colours will do.",
        "",
    ]
    if hasattr(world, "extra_rules"):  # (a variant of the table, such as ccb.brickweights)
        lines += world.extra_rules(others) + [""]
    costs = [f"{what} {world.cost_text(action)}" for action, what in BRICK_COST_WORDS if action in offered]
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


BRICK_COST_WORDS = [
    ("look_at_table", "looking over the table"),
    ("look_at_model", "at the model"),
    ("look_at_box", "at the box"),
    ("take", "taking"),
    ("put", "putting"),
    ("give", "giving"),
    ("point", "pointing"),
    ("show", "holding bricks up"),
    ("place", "putting a brick on"),
    ("remove", "taking one off"),
    ("attach", "pressing a section on"),
    ("lift", "lifting one off"),
    ("help", "going over to lend a hand"),
    ("read_whiteboard", "reading the whiteboard"),
]
BRICK_ID = {"type": "string", "description": "A brick id: the number under its picture in a pile."}
BRICKS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"brick": BRICK_ID, "count": {"type": "integer", "description": "How many bricks of that kind."}},
        "required": ["brick", "count"],
        "additionalProperties": False,
    },
    "description": "Which kinds of brick, and how many of each.",
}
ON = {"type": "string", "enum": ["model", "plate"], "description": "model: the model on the baseplate; plate: your own plate."}
ON_LOOK = {"type": "string", "description": 'What to look at: "model", "plate" for your own plate, or someone\'s name for theirs.'}
_SAME = {t["name"]: t for t in TOOLS}
BRICK_TOOLS = [
    _tool(
        "look_at_table",
        "Look over the loose bricks ({cost}): a picture of each pile or spot, one brick of each kind with its id and how "
        "many of it there are.",
        _SAME["look_at_table"]["input_schema"]["properties"],
    ),
    _tool(
        "look_at_model",
        "Look at the model being built, or at a plate, yours or anyone's ({cost}): a picture of it from one side or from "
        "above, with the letters and numbers of its studs, a list of every brick on it, layer by layer, and its sections.",
        {
            "view": {"type": "string", "enum": ["front", "right", "back", "left", "top"], "description": "Which side to look from; top is from above."},
            "on": ON_LOOK,
        },
    ),
    _tool("look_at_box", "Look at the box again ({cost}): the finished model from the front, from the back and from above."),
    _SAME["read_whiteboard"],
    _tool("take", "Pull bricks over to your own spot from the shared piles, the common pile first ({cost}).", {"bricks": BRICKS}),
    _tool(
        "put",
        "Move bricks from your spot (or else from a shared pile) to a shared pile ({cost}). A new pile name starts a new pile.",
        {"bricks": BRICKS, "pile": _SAME["put"]["input_schema"]["properties"]["pile"]},
    ),
    _tool(
        "give",
        "Hand bricks to someone, from your spot (or else from a shared pile); they land in that person's spot ({cost}).",
        {"bricks": BRICKS, "to": _SAME["give"]["input_schema"]["properties"]["to"]},
    ),
    _tool(
        "point",
        "Point at a stud of the baseplate or a kind of brick so others see what you mean ({cost}).",
        {"at": {"type": "string", "description": 'A stud such as "C2" (or "C2 layer 3"), or a brick id.'}, "to": TO},
    ),
    _tool(
        "show",
        "Hold up a brick of up to 4 kinds (from your spot or a shared pile) so everyone sees them ({cost}).",
        {"bricks": {"type": "array", "items": BRICK_ID, "description": "Brick ids."}, "to": TO},
    ),
    _tool(
        "place",
        "Put a brick on the model ({cost}), from your spot or else from a shared pile. It's pressed straight down with "
        "its corner nearest A1 on the given stud and stops on the highest brick under any part of it. Fails if no "
        "brick of that kind is within reach, or it would hang off the edge of the baseplate.",
        {
            "brick": BRICK_ID,
            "at": {"type": "string", "description": 'The stud under the brick\'s corner nearest A1, such as "C2".'},
            "turn": {"type": "integer", "enum": [0, 1], "description": "0: long side left to right (along the letters); 1: long side front to back (along the numbers)."},
            "on": ON,
        },
    ),
    _tool(
        "remove",
        "Take a brick off the model, or off your plate, into your spot ({cost}). Only a brick with nothing on it comes off.",
        {
            "at": {"type": "string", "description": 'Any stud the brick covers, such as "C2".'},
            "layer": {"type": "integer", "description": "The brick's layer, 1 = on the baseplate (or plate); 0 for whichever brick is on top there."},
            "on": ON,
        },
    ),
    _tool(
        "attach",
        "Press a whole section from your plate onto the model ({cost}). It goes straight down as one and stops as soon as any "
        "part of it meets a brick or the baseplate; every brick of it stays as it was in the section. Fails if it would hang "
        "off the edge of the baseplate.",
        {
            "section": {"type": "string", "description": 'A stud of your plate that the section stands on, such as "C2": the section of the top brick there.'},
            "to": {"type": "string", "description": 'The model\'s stud the section\'s part over that stud goes over, such as "F5"; the same stud, or "", to put it on where it stands on your plate.'},
            "turns": {"type": "integer", "enum": [0, 1, 2, 3], "description": "Quarter turns clockwise, seen from above, about that stud, before it goes on; 0 for none."},
        },
    ),
    _tool(
        "lift",
        "Take a whole section off the model onto your plate, where it stood ({cost}): the brick at a stud and every brick "
        "joined to it, above or below, and so on. The studs it stands on have to be clear on your plate.",
        {
            "at": {"type": "string", "description": 'Any stud a brick of the section covers, such as "C2".'},
            "layer": {"type": "integer", "description": "That brick's layer, 1 = on the baseplate; 0 for whichever brick is on top there."},
        },
    ),
    _SAME["say"],
    _SAME["write_note"],
    _SAME["edit_note"],
    _SAME["wait"],
]
