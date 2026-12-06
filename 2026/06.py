import re

import numpy as np
from aocd.models import Puzzle

YEAR = 2026
DAY = 6

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    connections = {}
    for line in data.splitlines():
        k, v = line.split("-")
        connections[int(k)] = set(map(int, v.split(",")))
    new_connections = {**connections}
    for k, v in connections.items():
        for c in v:
            if c not in new_connections:
                new_connections[c] = set()
            new_connections[c].add(k)
    connections = new_connections
    corners = []
    for k, v in connections.items():
        if len(v) == 2:
            corners.append(k)
    diag = [corners[0]]
    prev_on_diag = corners[0]
    p0 = -1
    p1 = -1
    while(True):
        connections[prev_on_diag]
        tmp = connections[prev_on_diag]
        try:
            tmp.remove(p0)
            tmp.remove(p1)
        except KeyError:
            pass
        try:
            p0, p1 = tmp
        except ValueError:
            break
        next_on_diag = (connections[p0] & connections[p1])
        next_on_diag.remove(prev_on_diag)
        next_on_diag = next_on_diag.pop()
        prev_on_diag = next_on_diag
        diag.append(prev_on_diag)
    return diag[(len(diag)-1)//2]
    breakpoint()


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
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
