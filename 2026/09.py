import sys
from copy import copy, deepcopy

sys.setrecursionlimit(20000)

from aocd.models import Puzzle

YEAR = 2026
DAY = 9

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
CHR2DIR = {
    "#": frozenset(),
    ".": frozenset([1, -1j, -1, 1j]),
    "|": frozenset([-1j, 1j]),
    "-": frozenset([-1, 1]),
    "F": frozenset([1j, 1]),
    "7": frozenset([-1, 1j]),
    "L": frozenset([1, -1j]),
    "J": frozenset([-1, -1j]),
}
DIR2CHR = {v: k for k, v in CHR2DIR.items()}
DIR2CHR[frozenset([1, -1j, -1])] = "."
DIR2CHR[frozenset([1, -1j, 1j])] = "."
DIR2CHR[frozenset([1, 1j, -1])] = "."
DIR2CHR[frozenset([1j, -1, -1j])] = "."

CHR2TIME = {
    "#": 0,
    ".": 0,
    "|": 2,
    "-": 3,
    "F": 5,
    "7": 7,
    "L": 11,
    "J": 13,
}


def print_grid(coord2chr, width, height):
    for y in range(height):
        for x in range(width):
            print(coord2chr[x + y * 1j], end="")
        print("")


def print_from_dirs(coord2dirs, width, height):
    coord2chr = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    print_grid(coord2chr, width, height)


def dir_map(coord2chr, width, height):
    out = {}
    for y in range(height):
        for x in range(width):
            coord = x + y * 1j
            dirs = set(CHR2DIR[coord2chr[coord]])
            if x == 0:
                dirs -= {-1}
            elif x == width - 1:
                dirs -= {1}
            if y == 0:
                dirs -= {-1j}
            elif y == height - 1:
                dirs -= {1j}
            out[coord] = dirs
    return out


def fill(coord2dirs, width, height):
    updated = True
    while updated:
        updated = False
        for y in range(height):
            for x in range(width):
                coord = x + y * 1j
                dirs = coord2dirs[coord]
                if len(dirs) > 2:
                    open_connections = set()
                    fixed_connections = set()
                    for d in dirs:
                        neigh = coord + d
                        if -d in coord2dirs.get(neigh, set()):
                            open_connections.add(d)
                            if len(coord2dirs[neigh]) == 2:
                                fixed_connections.add(d)
                    if len(fixed_connections) == 2:
                        coord2dirs[coord] = fixed_connections
                        updated = True
                    elif len(open_connections) == 2:
                        coord2dirs[coord] = open_connections
                        updated = True


def a(data):
    coord2chr = dict()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            coord = x + y * 1j
            coord2chr[coord] = c
    width = x + 1
    height = y + 1
    coords = set(coord2chr)
    coord2dirs = dir_map(coord2chr, width, height)
    # Fill in what we can
    fill(coord2dirs, width, height)
    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    return sum(
        CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
        for coord, ch in filled.items()
    )


example = puzzle.examples[0]
example_answer = a(example.input_data)
print(f"Example answer: {example_answer} (expecting: 290521)")
assert example_answer == 290521
answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 7962637561


def connected(map_in):
    import networkx as nx
    G = nx.Graph()
    for coord, dirs in map_in.items():
        for d in dirs:
            G.add_edge(coord, coord + d)
    return nx.is_connected(G)


# Part b
def b(data):
    coord2chr = dict()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            coord = x + y * 1j
            coord2chr[coord] = c
    width = x + 1
    height = y + 1
    coords = set(coord2chr)
    coord2dirs = dir_map(coord2chr, width, height)
    # Fill in what we can
    fill(coord2dirs, width, height)
    # ...
    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    to_visit = {coord for coord, c in filled.items() if c not in {"#"}}

    solutions = []
    def visit(path):
        new_map = deepcopy(coord2dirs)
        for i in range(1, len(path) - 1):
            prev_dir = path[i] - path[i - 1]
            next_dir = path[i + 1] - path[i]
            new_map[path[i]] = {-prev_dir, next_dir}
        new_map[0] = {1, 1j}  # FIXME

        fill(new_map, width, height)

        node = path[-1]
        prev_dir = path[-1] - path[-2]

        # if not connected(new_map):
        #     print("bra")
        #     return

        if not to_visit - set(path):
            solutions.append(new_map)
            return

        dirs = new_map[node] - {-prev_dir}
        for d in dirs:
            if node + d in path:
                continue
            if node + d not in to_visit - set(path):
                continue
            if -d not in new_map[node + d]:
                continue
            new_path = copy(path)
            new_path.append(node + d)
            visit(new_path)


    visit([-1j, 0, 1])
    coord2dirs = solutions[0]
    fill(coord2dirs, width, height)
    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    return sum(
        CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
        for coord, ch in filled.items()
    )


example_data = """...#..
......
F...F.
L..7..
......
...#.."""
example_answer = b(example_data)
print(f"Example answer: {example_answer} (expecting: 662985)")
assert example_answer == 662985
example_data = """..........
.|.F..|...
..|....-..
...L.F-..J
L...#...-.
.....-...|
..7#L..|..
|.........
..||..-.-.
.........."""
example_answer = b(example_data)
print(f"Example answer: {example_answer} (expecting: 2663193)")
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
