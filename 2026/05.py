from itertools import product

import sys
sys.setrecursionlimit(10000)

import numpy as np
from aocd.models import Puzzle

YEAR = 2026
DAY = 5

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    buttons = data.split(" ")
    funcs = []
    for button in buttons:
        arg = button.strip("[]")
        if len(arg) == 1:
            func = f"lambda x: {arg} if x == 0 else int(str(x) + \"{arg}\")"
        elif arg[0] == "*":
            func = f"lambda x: x * int({arg[1]})"
        elif arg[0] == "/":
            func = f"lambda x: x // int({arg[1]})"
        elif arg[2] == ">":
            func = f"lambda x: int(str(x).replace(*\"{arg}\".split(\"->\")))"
        elif arg == "oct":
            func = f"lambda x: int(oct(x)[2:])"
        elif arg == "bksp":
            func = f"lambda x: int(str(x)[:-1] or 0)"
        else:
            print("!!!!!!!!!!!!!!!!!!!!")
        funcs.append(eval(func))
    numbers = set()
    for f0, f1, f2 in product(funcs, repeat=3):
        tmp = f0(0)
        numbers.add(tmp)
        tmp = f1(tmp)
        numbers.add(tmp)
        tmp = f2(tmp)
        numbers.add(tmp)
    return sum(numbers)


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 21813

# Part b
def b(data):
    buttons = data.split(" ")
    funcs = []
    for button in buttons:
        arg = button.strip("[]")
        if len(arg) == 1:
            func = f"lambda x: {arg} if x == 0 else int(str(x) + \"{arg}\")"
        elif arg[0] == "*":
            func = f"lambda x: x * int({arg[1]})"
        elif arg[0] == "/":
            func = f"lambda x: x // int({arg[1]})"
        elif arg[2] == ">":
            func = f"lambda x: int(str(x).replace(*\"{arg}\".split(\"->\")))"
        elif arg == "oct":
            func = f"lambda x: int(oct(x)[2:])"
        elif arg == "bksp":
            func = f"lambda x: int(str(x)[:-1] or 0)"
        else:
            print("!!!!!!!!!!!!!!!!!!!!")
        funcs.append(eval(func))
    numbers = set()
    def press(x):
        res = []
        for func in funcs:
            tmp = func(x)
            if tmp < 10000 and tmp not in numbers:
                res.append(tmp)
        numbers.update(res)
        for r in res:
            press(r)
    numbers.add(0)
    press(0)
    print(numbers)
    return sum(numbers)


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
