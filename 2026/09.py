import sys
from copy import copy, deepcopy
from functools import cache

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
    map_in = deepcopy(coord2dirs)
    updated = True
    while updated:
        updated = False
        for y in range(height):
            for x in range(width):
                coord = x + y * 1j
                dirs = map_in[coord]
                if len(dirs) > 2:
                    open_connections = set()
                    fixed_connections = set()
                    for d in dirs:
                        neigh = coord + d
                        if -d in map_in.get(neigh, set()):
                            open_connections.add(d)
                            if len(map_in[neigh]) == 2:
                                fixed_connections.add(d)
                    if len(fixed_connections) == 2:
                        map_in[coord] = fixed_connections
                        updated = True
                    elif len(open_connections) == 2:
                        map_in[coord] = open_connections
                        updated = True
                    else:
                        # Check so that things aren't broken
                        if len(open_connections) < 2:
                            print("AAAA")
                            return
    return map_in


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
    coord2dirs = fill(coord2dirs, width, height)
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


def cycle(map_in, coord):
    path = [coord]
    d = list(map_in[coord])[0]
    while True:
        coord += d
        if coord in path:
            return True
        path.append(coord)
        d = map_in[coord] - {-d}
        if len(d) > 1:
            break
        d = d.pop()
    return False


def fill2(coord2dirs, width, height):
    map_in = deepcopy(coord2dirs)
    damaged = [coord for coord, dirs in map_in.items() if len(dirs) > 2]
    while damaged:
        #print(len(damaged))
        coord = damaged.pop(0)
        dirs = map_in[coord]
        if len(dirs) > 2:
            open_connections = set()
            fixed_connections = set()
            for d in dirs:
                neigh = coord + d
                if -d in map_in.get(neigh, set()):
                    open_connections.add(d)
                    if len(map_in[neigh]) == 2:
                        fixed_connections.add(d)
            if len(fixed_connections) == 2:
                map_in[coord] = fixed_connections
                continue
            elif len(open_connections) == 2:
                map_in[coord] = open_connections
                continue
            else:
                if len(fixed_connections) > 2:
                    # Messed up...
                    print("mess")
                    return None
                # What should we do...
                if len(open_connections) == 3:
                    # Check the open connections
                    if not len(fixed_connections) == 1:
                        damaged.append(coord)
                        continue
                    orig = copy(map_in[coord])
                    fixed_connection = fixed_connections.pop()
                    candidates = set()
                    for d in open_connections:
                        tmp = deepcopy(map_in)
                        tmp[coord] = {fixed_connection, d}
                        tmp = fill(tmp, width, height)
                        # check cycles
                        if tmp is not None and not cycle(tmp, coord):
                            candidates.add(d)
                    if len(candidates) == 1:
                        print(coord)
                        map_in[coord] = {fixed_connection, candidates.pop()}
                        print_from_dirs(map_in, width, height)
                        breakpoint()
                        continue
                    else:
                        # TODO: Handle more than one candidate...
                        # check for cycles?
                        # Give up and restore this coord
                        map_in[coord] = orig
                        damaged.append(coord)
                elif len(open_connections) == 4:
                    # Let's assume that we don't need to
                    # handle this case and that there will
                    # always be something with only 3.
                    damaged.append(coord)
                # Check so that things aren't broken
                elif len(open_connections) < 1:
                    # Something is broken...
                    print("AA")
                    return None
                else:
                    return None
    # Check...
    return map_in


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
    coord2dirs = fill(coord2dirs, width, height)
    coord2dirs = fill2(coord2dirs, width, height)
    print_from_dirs(coord2dirs, width, height)
    breakpoint()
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
assert example_answer == 2663193
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
