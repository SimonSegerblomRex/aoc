import sys
from copy import copy, deepcopy
from functools import cache
from itertools import combinations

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
                        for d in {1, -1j, -1, 1j} - fixed_connections:
                            tmp = map_in.get(coord + d, set([2, 2, 2]))
                            if not tmp:
                                continue
                            tmp -= {-d}
                            if not tmp:
                                return
                        updated = True
                    elif len(open_connections) == 2:
                        map_in[coord] = open_connections
                        for d in {1, -1j, -1, 1j} - open_connections:
                            tmp = map_in.get(coord + d, set([2, 2, 2]))
                            if not tmp:
                                continue
                            tmp -= {-d}
                            if not tmp:
                                return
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
    tmp = deepcopy(map_in)
    path = [coord]
    d = list(map_in[coord])[0]
    # TODO: set of visited nodes?
    while True:
        coord += d
        if coord in path:
            return True, path
        path.append(coord)
        d = tmp[coord] - {-d}
        if not d:
            # not a cycle, but bad...
            return True, path
        if len(d) != 1:
            return False, path
        d = d.pop()


def fill3(coord2dirs, width, height):
    map_in = deepcopy(coord2dirs)
    path_length = len([coord for coord, dirs in map_in.items() if len(dirs) != 0])
    damaged = [coord for coord, dirs in map_in.items() if len(dirs) > 2]
    coord = damaged.pop(0)
    dirs = map_in[coord]
    for d0, d1 in combinations(dirs, 2):
        tmp = deepcopy(map_in)
        tmp[coord] = {d0, d1}
        abort = False
        for dd in {1, -1j, -1, 1j} - {d0, d1}:
            tt = tmp.get(coord + dd, set([2, 2, 2]))
            tt -= {-dd}
            if len(tt) < 2:
                print("!!!")
                print(dd)
                abort = True
                break
        if abort:
            continue
        tmp = fill(tmp, width, height)
        for ccc in tmp:
            if not tmp[ccc]:
                print("0")
                continue
            if len(tmp[ccc]) == 1:
                print("1")
                abort = True
                break
            cc, pp = cycle(tmp, ccc)
            if cc:
                # cycle...
                if len(pp) == path_length:
                    print("Done")
                    print_from_dirs(tmp, width, height)
                    #breakpoint()
                    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in tmp.items()}
                    print(sum(
                        CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
                        for coord, ch in filled.items()
                    ))
                    exit()
                    return tmp
                # small cycle...
                abort = True
                break
        if abort:
            continue
        #breakpoint()
        # all good..?
        return fill3(tmp, width, height)


def fill2(coord2dirs, width, height):
    map_in = deepcopy(coord2dirs)
    damaged = [coord for coord, dirs in map_in.items() if len(dirs) > 2]
    path_length = len([coord for coord, dirs in map_in.items() if len(dirs) != 0])
    while damaged:
        print(len(damaged))
        coord = damaged.pop(0)
        dirs = map_in[coord]
        open_connections = set()
        fixed_connections = set()
        for d in dirs:
            neigh = coord + d
            if -d in map_in.get(neigh, set()):
                open_connections.add(d)
                if len(map_in[neigh]) == 2:
                    fixed_connections.add(d)
        if len(fixed_connections) == 2:
            if len(open_connections) > 2:
                breakpoint()
            continue
        # Should have at least 3 open connections
        if len(open_connections) < 3:
            print("Why not open...")
            breakpoint()
        # Should have less than 2 fixed connections
        if not len(fixed_connections) < 2:
            print("Why fixed...")
            breakpoint()
            print("ok")
        orig = copy(map_in[coord])
        candidates = set()
        for d0, d1 in combinations(open_connections,2):
            if fixed_connections:
                if not fixed_connections & {d0, d1}:
                    continue
            tmp = deepcopy(map_in)
            tmp[coord] = {d0, d1}
            abort = False
            for dd in {1, -1j, -1, 1j} - tmp[coord]:
                tt = tmp.get(coord + dd, set([2, 2, 2]))
                tt -= {-dd}
                if len(tt) < 2:
                    abort = True
            if abort:
                continue
            tmp = fill(tmp, width, height)
            if tmp is None:
                continue
            #print()
            #print_from_dirs(tmp, width, height)
            #print()
            # check cycles
            #for dd in {0, 1, -1j, -1, 1j, 1 -1j, -1 -1j, -1 + 1j, 1 + 1j}:
            for ccc in tmp:
                #if coord + dd not in tmp:
                #    continue
                if not tmp[ccc]:
                    continue
                if len(tmp[ccc]) == 1:
                    break
                cc, pp = cycle(tmp, ccc)
                if cc:
                    # cycle...
                    if len(pp) == path_length:
                        print("Done")
                        return tmp
                    # small cycle...
                    break
            else:
                # all good..?
                cc, pp = cycle(tmp, 0)
                if cc:
                    if len(pp) == path_length:
                        print("Done")
                        filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in tmp.items()}
                        print(sum(
                            CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
                            for coord, ch in filled.items()
                        ))
                        exit()
                        return tmp
                    breakpoint()
                    print("naj")
                    damaged.append(coord)
                    continue
                continue

    return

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
    coord2dirs = fill3(coord2dirs, width, height)
    print_from_dirs(coord2dirs, width, height)
    filled = {coord: DIR2CHR[frozenset(dirs)] for coord, dirs in coord2dirs.items()}
    return sum(
        CHR2TIME[ch] * (1 + int(coord.imag) + 1000 * int(coord.real))
        for coord, ch in filled.items()
    )


#example_data = """...#..
#......
#F...F.
#L..7..
#......
#...#.."""
#example_answer = b(example_data)
#print(f"Example answer: {example_answer} (expecting: 662985)")
#assert example_answer == 662985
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
"""b: 8717502025
wrong answer: That's not the right answer; your answer is too low.  If you're stuck, make sure you're using the full input data; there are also some general tips on the about page, or you can ask for hints on the subreddit.  Please wait one minute before trying again. [Return to Day 9]
That's not the right answer; your answer is too low. """
"""b: 8717658155
wrong answer: That's not the right answer; your answer is too low."""
