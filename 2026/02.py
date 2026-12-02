from collections import Counter

from aocd.models import Puzzle

YEAR = 2026
DAY = 2

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    pattern = "roygbv"
    pos = 0
    for target in data:
        while True:
            pos += 1
            if pattern[pos % len(pattern)] == target:
                break
    return pos


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 3415


# Part b
def b(data):
    pattern = "roygbv"
    instructions = Counter(data)
    pos = 0
    while instructions:
        current = pattern[pos % len(pattern)]
        candidates = set(instructions)
        for target in current + pattern[::-1]:
            if target in candidates:
                break
        instructions[target] -= 1
        if instructions[target] == 0:
            del instructions[target]
        while True:
            pos += 1
            if pattern[pos % len(pattern)] == target:
                break
    return pos


answer = b(puzzle.input_data)
print("b:", answer)
assert answer == 5467
