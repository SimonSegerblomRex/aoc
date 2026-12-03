from itertools import combinations

import numpy as np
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
                coords.add((x, y))
    squares = set()
    for combo in combinations(coords, 2):
        #print(combo)
        c0, c1 = sorted(combo)
        (x0, y0), (x1, y1) = c0, c1
        if x0 == x1:
            # Vertical line
            s = y1 - y0
            c2 = (x0 + s, y0)
            c3 = (x1 + s, y0)
            if c2 in coords and c3 in coords:
                tmp = frozenset([c0, c1, c2, c3])
                if len(tmp) == 4:
                    squares.add(tmp)
            c2 = (x0 - s, y0)
            c3 = (x1 - s, y0)
            if c2 in coords and c3 in coords:
                tmp = frozenset([c0, c1, c2, c3])
                if len(tmp) == 4:
                    squares.add(tmp)
        if y0 == y1:
            # Horizontal line
            s = x1 - x0
            c2 = (x0, y0 + s)
            c3 = (x1, y0 + s)
            if c2 in coords and c3 in coords:
                tmp = frozenset([c0, c1, c2, c3])
                if len(tmp) == 4:
                    squares.add(tmp)
            c2 = (x0, y0 - s)
            c3 = (x1, y0 - s)
            if c2 in coords and c3 in coords:
                tmp = frozenset([c0, c1, c2, c3])
                if len(tmp) == 4:
                    squares.add(tmp)
    return len(squares)

data = """#.#.#
.....
#.#.#
.....
#.#.#"""
answer = a(data)
print("a:", answer)
answer = a(puzzle.input_data)
breakpoint()
puzzle.answer_a = answer


# Part b
def b(data):
    print(data)
    breakpoint()


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
