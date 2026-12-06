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
    corners = set()
    border = set()
    for k, v in connections.items():
        if len(v) == 2:
            corners.add(k)
        if 2 <= len(v) <= 3:
            border.add(k)
    orig = corners.pop()
    coords = {orig: 0}
    prev, _ = connections[orig]
    coords[prev] = 1
    d = 1
    while True:
        tmp = connections[prev]
        new = (tmp & border) - set(coords)
        if not new:
            # time to update corners and borders
            new = tmp - set(coords)
            d *= 1j
            for v in connections.values():
                v -= set(coords)
            corners = set()
            border = set()
            for k, v in connections.items():
                if len(v) == 2:
                    corners.add(k)
                if 2 <= len(v) <= 3:
                    border.add(k)
            corners -= new
            try:
                p0, p1 = connections[list(new)[0]]
            except ValueError:
                break
            prevprevcoord = coords[prev] + 1j
            for p, v in coords.items():
                if v == prevprevcoord:
                    print("AA")
                    connections[list(new)[0]] -= connections[p]
        else:
            if len(new) > 1:
                print("hmmmmm")
                breakpoint()
            assert len(new) == 1
        new = new.pop()
        coords[new] = coords[prev] + d
        if new in corners:
            # arrived at corner
            d *= 1j
        prev = new
    # TODO: add center coord
    #dd = coords[1] * 1j - (47 + 30*1j)
    #for k, v in coords.items():
    #    v -= dd
    #(Pdb) (59 + 29*1j) - (30 + 47*1j)
    #(29-18j)
    #(Pdb) coords[2]*-1 - coords[1]*-1
    #(29-18j)
    tmp = {}
    for k, v in coords.items():
        tmp[k] = -v.imag + v.real * -1j  # real input
        #tmp[k] = v.imag + v.real * -1j  # example
    coords = tmp
    dd = coords[1] - (47 + 30*1j)  # real input
    #dd = coords[1] - (11 + 20*1j)  # example
    tmp = {}
    for k, v in coords.items():
        tmp[k] = v - dd
    coords = tmp
    print(coords[1])
    print(coords[2])
    print(coords[3])
    print(f"{int(coords[7].real)},{int(coords[7].imag)}")
    breakpoint()
    print(f"{int(coords[2026].real)},{int(coords[2026].imag)}")
    return f"{int(coords[2026].real)},{int(coords[2026].imag)}"


# for example in puzzle.examples:
#    if example.answer_b:
#        example_answer = b(example.input_data)
#        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
#        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
