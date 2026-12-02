from collections import Counter

from aocd.models import Puzzle

YEAR = 2026
DAY = 2

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    waypoints = "roygbv" * 2
    s = 0
    for i in data:
        current = waypoints[s % len(waypoints)]
        next_chunk = waypoints[waypoints.find(current) :]
        if next_chunk[0] == i:
            next_chunk = next_chunk[1:]
            s += 1
        dist = next_chunk.find(i)
        s += dist
    return s


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 3415


# Part b
def b(data):
    waypoints = "roygbv" * 2
    instructions = Counter(data)
    s = 0
    while sum(instructions.values()) > 0:
        current = waypoints[s % len(waypoints)]
        reverse = waypoints[::-1]
        best_start = reverse.find(current)
        order_to_try = reverse[best_start : best_start + 6]
        for best in order_to_try:
            if instructions[best] > 0:
                i = best
                instructions[i] -= 1
                break
        next_chunk = waypoints[waypoints.find(current) :]
        if next_chunk[0] == i:
            next_chunk = next_chunk[1:]
            s += 1
        dist = next_chunk.find(i)
        s += dist
    return s


answer = b(puzzle.input_data)
print("b:", answer)
assert answer == 5467
