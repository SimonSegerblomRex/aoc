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


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 1315


# Part b
def b(data, target_coords, wanted_coord_id):
    connections = {}
    for line in data.splitlines():
        k, v = line.split("-")
        connections[int(k)] = set(map(int, v.split(",")))
    new_connections = {**connections}
    for k, v in connections.items():
        for c in v:
            if c not in new_connections:
                new_connections[c] = set()
            new_connections[c].add(k)
    connections = new_connections
    corners = set()
    border = set()
    for k, v in connections.items():
        if len(v) == 2:
            corners.add(k)
        if 2 <= len(v) <= 3:
            border.add(k)
    orig = corners.pop()
    coords = {orig: 0}
    prev, _ = connections[orig]
    coords[prev] = 1
    d = 1
    while True:
        tmp = connections[prev]
        new = (tmp & border) - set(coords)
        if not new:
            # time to update corners and borders
            new = tmp - set(coords)
            d *= 1j
            for v in connections.values():
                v -= set(coords)
            corners = set()
            border = set()
            for k, v in connections.items():
                if len(v) == 2:
                    corners.add(k)
                if 2 <= len(v) <= 3:
                    border.add(k)
            corners -= new
            try:
                p0, p1 = connections[list(new)[0]]
            except ValueError:
                break
            prevprevcoord = coords[prev] + 1j
            for p, v in coords.items():
                if v == prevprevcoord:
                    connections[list(new)[0]] -= connections[p]
        else:
            if len(new) > 1:
                print("hmmmmm")
                breakpoint()
            assert len(new) == 1
        new = new.pop()
        coords[new] = coords[prev] + d
        if new in corners:
            # arrived at corner
            d *= 1j
        prev = new
    # TODO: add center coord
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
