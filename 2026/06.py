from collections import defaultdict

from aocd.models import Puzzle

YEAR = 2026
DAY = 6

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    # Map all connections
    connections = defaultdict(set)
    for line in data.splitlines():
        from_, *to_ = map(int, line.replace("-", ",").split(","))
        connections[from_] |= set(to_)
        for id_ in to_:
            connections[id_].add(from_)
    # Find the corners
    corners = set()
    for id_, to_ in connections.items():
        if len(to_) == 2:
            corners.add(id_)
    # Traverse the diagonal
    curr_id = corners.pop()
    prev_neighbours = set()
    diag = [curr_id]
    while True:
        neigh_0, neigh_1 = connections[curr_id] - prev_neighbours
        curr_id = (connections[neigh_0] & connections[neigh_1] - {curr_id}).pop()
        diag.append(curr_id)
        if curr_id in corners:
            break
        prev_neighbours = set([neigh_0, neigh_1])

    return diag[(len(diag) - 1) // 2]


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 1315


# Part b
def b(data, target_coords, wanted_coord_id):
    # Map all connections
    connections = defaultdict(set)
    for line in data.splitlines():
        from_, *to_ = map(int, line.replace("-", ",").split(","))
        connections[from_] |= set(to_)
        for id_ in to_:
            connections[id_].add(from_)
    # Find the corners and the border
    def get_corners_and_border():
        corners = set()
        border = set()
        for id_, to_ in connections.items():
            if len(to_) == 2:
                corners.add(id_)
                border.add(id_)
            elif len(to_) == 3:
                border.add(id_)
        return corners, border

    corners, border = get_corners_and_border()
    # Pick one corner to start in
    prev = corners.pop()
    # Pick one of neighbour on the border
    curr = (connections[prev] & border).pop()
    border.remove(prev)
    border.remove(curr)
    # Set the coordinate system
    coords = {
        prev: 0,  # (0, 0)
        curr: 1,  # (1, 0)
    }
    direction = 1
    # Traverse the border and spiral into the center
    while True:
        next_ = connections[curr] & border
        if not next_:
            # Add center coord and break
            coords[curr] = coords[curr] + direction
            break
        if len(next_) > 1:
            # Spiraling in...
            next_ -= connections[prevprev]
            assert len(next_) == 1
        next_ = next_.pop()
        coords[next_] = coords[curr] + direction
        prevprev, prev, curr = prev, curr, next_
        border.remove(curr)
        if not border:
            # Time to update corners and borders
            for v in connections.values():
                v -= set(coords)
            corners, border = get_corners_and_border()
            # Remove next corner to avoid double turn
            corners -= connections[curr] & border
            direction *= 1j
        if curr in corners:
            # Arrived at corner, turning
            direction *= 1j
    # Flip, rotate, and translate coordinate system
    diff_coords = coords[2] - coords[1]
    diff_target = target_coords[2] - target_coords[1]
    swap_coords = abs(diff_coords.real) == abs(diff_target.imag)
    if swap_coords:
        coords = {k: v.imag + v.real * 1j for k, v in coords.items()}
    diff_coords = coords[2] - coords[1]
    sign_real = diff_coords.real / diff_target.real
    sign_imag = diff_coords.imag / diff_target.imag
    coords = {
        k: v.real * sign_real + v.imag * sign_imag * 1j for k, v in coords.items()
    }
    d = coords[1] - target_coords[1]
    coords = {k: v - d for k, v in coords.items()}
    return f"{int(coords[wanted_coord_id].real)},{int(coords[wanted_coord_id].imag)}"


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(
            example.input_data,
            target_coords={
                1: 11 + 20 * 1j,
                2: 10 + 22 * 1j,
                3: 12 + 20 * 1j,
            },
            wanted_coord_id=7,
        )
        print(f"Example answer: {example_answer} (expecting: 12,22)")
        assert str(example_answer) == "12,22"
answer = b(
    puzzle.input_data,
    target_coords={
        1: 47 + 30 * 1j,
        2: 29 + 59 * 1j,
        3: 56 + 35 * 1j,
    },
    wanted_coord_id=2026,
)
print("b:", answer)
assert answer == "33,51"
