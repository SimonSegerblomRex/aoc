from collections import Counter
from math import prod

from aocd.models import Puzzle

YEAR = 2026
DAY = 1

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    ids = map(int, data.splitlines())
    counts = Counter(ids).most_common()
    return prod((count[0] for count in counts[:3]))


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 164978112


# Part b
def b(data):
    ids = map(int, data.splitlines())
    counts = Counter(ids).most_common()
    return prod((count[0] for count in counts[-3:]))


answer = b(puzzle.input_data)
print("b:", answer)
assert answer == 115458408
