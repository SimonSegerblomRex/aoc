import sys
from copy import deepcopy
from functools import cache

sys.setrecursionlimit(20000)

from aocd.models import Puzzle

YEAR = 2026
DAY = 9

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
CHR2DIR = {
    "#": frozenset(),
    ".": frozenset([(1, 0), (0, -1), (-1, 0), (0, 1)]),
    "|": frozenset([(0, -1), (0, 1)]),
    "-": frozenset([(-1, 0), (1, 0)]),
    "F": frozenset([(0, 1), (1, 0)]),
    "7": frozenset([(-1, 0), (0, 1)]),
    "L": frozenset([(1, 0), (0, -1)]),
    "J": frozenset([(-1, 0), (0, -1)]),
}
DIR2CHR = {v: k for k, v in CHR2DIR.items()}
DIR2CHR[frozenset([(1, 0), (0, -1), (-1, 0)])] = "."
DIR2CHR[frozenset([(1, 0), (0, -1), (0, 1)])] = "."
DIR2CHR[frozenset([(1, 0), (0, 1), (-1, 0)])] = "."
DIR2CHR[frozenset([(0, 1), (-1, 0), (0, -1)])] = "."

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
            print(coord2chr[(x, y)], end="")
        print("")


def dir_map(coord2chr, width, height):
    out = {}
    for y in range(height):
        for x in range(width):
            coord = (x, y)
            dirs = set(CHR2DIR[coord2chr[coord]])
            if x == 0:
                dirs -= {(-1, 0)}
            elif x == width - 1:
                dirs -= {(1, 0)}
            if y == 0:
                dirs -= {(0, -1)}
            elif y == height - 1:
                dirs -= {(0, 1)}
            out[coord] = dirs
    return out


def fill(coord2dirs, width, height):
    updated = True
    while updated:
        updated = False
        for y in range(height):
            for x in range(width):
                coord = (x, y)
                dirs = coord2dirs[coord]
                if len(dirs) > 2:
                    open_connections = set()
                    fixed_connections = set()
                    for d in dirs:
                        neigh = (coord[0] + d[0], coord[1] + d[1])
                        if (-d[0], -d[1]) in coord2dirs.get(neigh, set()):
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
            coord = (x, y)
            coord2chr[coord] = c
    width = x + 1
    height = y + 1
    coords = set(coord2chr)
    coord2dirs = dir_map(coord2chr, width, height)
    # Fill in what we can
    fill(coord2dirs, width, height)
    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    return sum(
        CHR2TIME[ch] * (1 + int(coord[1]) + 1000 * int(coord[0]))
        for coord, ch in filled.items()
    )


example = puzzle.examples[0]
example_answer = a(example.input_data)
print(f"Example answer: {example_answer} (expecting: 290521)")
assert example_answer == 290521
answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 7962637561


# Part b
def b(data):
    coord2chr = dict()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            coord = (x, y)
            coord2chr[coord] = c
    width = x + 1
    height = y + 1
    coords = set(coord2chr)
    coord2dirs = dir_map(coord2chr, width, height)
    # Fill in what we can
    fill(coord2dirs, width, height)
    solutions = set()

    @cache
    def find_path(map_in):
        # def find_path(map_in, curr, to_visit, prev_dir):
        map_in = {k: set(v) for k, v in map_in}
        to_visit = {
            coord for coord, dirs in map_in.items() if DIR2CHR[frozenset(dirs)] == "."
        }
        pipe = {
            coord
            for coord, dirs in map_in.items()
            if DIR2CHR[frozenset(dirs)] not in [".", "#"]
        }
        # Walk as far as you can
        start = (0, 0)
        curr = (1, 0)
        d = (1, 0)
        visited = set()
        visited.add(start)
        visited.add(curr)
        while True:
            dirs = set(map_in.get(curr, set()))
            dirs -= {(-d[0], -d[1])}
            if len(dirs) != 1:
                break
            d = dirs.pop()
            curr = (curr[0] + d[0], curr[1] + d[1])
            if pipe == visited:
                fill(coord2dirs, width, height)
                filled = {
                    coord: DIR2CHR[frozenset(dirs)] for coord, dirs in map_in.items()
                }
                solutions.add(
                    sum(
                        CHR2TIME[ch] * (1 + int(coord[1]) + 1000 * int(coord[0]))
                        for coord, ch in filled.items()
                    )
                )
            if curr in visited:
                return
            visited.add(curr)
        dirs = list(map_in[curr])
        prev_dir = d
        # Find paths from here...
        for d in dirs:
            if (curr[0] + d[0], curr[1] + d[1]) not in to_visit:
                continue
            new_map = deepcopy(map_in)
            new_map[curr] = {(-prev_dir[0], -prev_dir[1]), d}
            br = False
            for n in {(1, 0), (0, -1), (-1, 0), (0, 1)} - new_map[curr]:
                tmp = new_map.get(
                    (curr[0] + n[0], curr[1] + n[1]), set([(1, 1), (1, 1), (1, 1)])
                )
                tmp -= {(-n[0], -n[1])}
                if len(tmp) < 1:  # <=1?
                    br = True
            fill(new_map, width, height)
            for coord in to_visit:
                if len(new_map[coord]) <= 1:
                    br = True
            if br:
                continue
            find_path(tuple(sorted((k, tuple(v)) for k, v in new_map.items())))

    find_path(tuple(sorted((k, tuple(v)) for k, v in coord2dirs.items())))
    return solutions.pop()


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
