import sys
from copy import deepcopy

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
    def find_path(map_in, curr, goal, prev_dir):
        #filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in map_in.items()}
        #print_grid(filled, width, height)
        #breakpoint()
        if curr == goal:
            print("AAAAAAAAAAAAAOOOOOO")
            filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in map_in.items()}
            print_grid(filled, width, height)
            print(sum(
                CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
                for coord, ch in filled.items()
            ))
            return
        # Walk as far as you can
        while True:
            dirs = set(map_in.get(curr, set()))
            dirs -= {-prev_dir}
            if len(dirs) != 1:
                break
            prev_dir = dirs.pop()
            curr += prev_dir
            if curr == goal:
                print("AAAAAAAAAAAAA")
                filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in map_in.items()}
                print_grid(filled, width, height)
                print(sum(
                    CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
                    for coord, ch in filled.items()
                ))
                return
        # Find paths from here...
        #print(len(dirs))
        for d in dirs:
            new_map = deepcopy(map_in)
            new_map[curr] = {-prev_dir, d}
            fill(new_map, width, height)
            find_path(new_map, curr, goal, prev_dir)

    hmm = find_path(coord2dirs, 1, 1j, 1)
    breakpoint()
    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    print_grid(filled, width, height)
    return sum(
        CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
        for coord, ch in filled.items()
    )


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
example_data = """F-7#F7
L.....
F..JF.
L..7..
F.....
L-J#LJ"""
example_answer = b(example_data)
print(f"Example answer: {example_answer} (expecting: 2663193)")
assert example_answer == 2663193
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
