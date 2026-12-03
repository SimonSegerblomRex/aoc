from itertools import combinations

from aocd.models import Puzzle

YEAR = 2026
DAY = 3

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    coords = set()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            if c == "#":
                coords.add(x + y*1j)
    squares = set()
    for c0, c1 in combinations(coords, 2):
        d = c1 - c0
        c2 = c0 + d * 1j
        c3 = c1 + d * 1j
        if (c0.real == c1.real) or (c0.imag == c1.imag):
            tmp = frozenset([c0, c1, c2, c3])
            if len(tmp) == 4 and c2 in coords and c3 in coords:
                squares.add(tmp)
    return len(squares)

answer = a(puzzle.input_data)
print(answer)
assert answer == 327


# Part b
def b(data):
    coords = set()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            if c == "#":
                coords.add(x + y*1j)
    squares = set()
    for c0, c1 in combinations(coords, 2):
        d = c1 - c0
        c2 = c0 + d * 1j
        c3 = c1 + d * 1j
        tmp = frozenset([c0, c1, c2, c3])
        if len(tmp) == 4 and c2 in coords and c3 in coords:
            squares.add(tmp)
    return len(squares)


answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
