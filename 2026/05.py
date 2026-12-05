import sys
from itertools import product

sys.setrecursionlimit(10000)

from aocd.models import Puzzle

YEAR = 2026
DAY = 5

puzzle = Puzzle(year=YEAR, day=DAY)


def get_funcs(data):
    buttons = data.split(" ")
    funcs = []
    for button in buttons:
        arg = button.strip("[]")
        if len(arg) == 1:
            func = eval(f'lambda x: {arg} if x == 0 else int(str(x) + "{arg}")')
        elif arg[0] == "*":
            func = eval(f"lambda x: x * {arg[1]}")
        elif arg[0] == "/":
            func = eval(f"lambda x: x // {arg[1]}")
        elif arg[2] == ">":
            func = eval(f'lambda x: int(str(x).replace({'"{}", "{}"'.format(*arg.split("->"))}))')
        elif arg == "oct":
            func = lambda x: int(oct(x)[2:])
        elif arg == "bksp":
            func = lambda x: int(str(x)[:-1] or 0)
        else:
            raise ValueError(f"Unhandled button: {arg}")
        funcs.append(func)
    return funcs


# Part a
def a(data):
    funcs = get_funcs(data)
    numbers = set()
    for combos in product(funcs, repeat=3):
        val = 0
        for func in combos:
            numbers.add(val := func(val))
    return sum(numbers)


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 21813


# Part b
def b(data):
    funcs = get_funcs(data)
    numbers = set()

    def press(val_in):
        new_vals = set()
        for func in funcs:
            val = func(val_in)
            if val < 10000 and val not in numbers:
                new_vals.add(val)
        # Not possible to use
        #   numbers |= new_vals
        # here with python 3.13.5 (UnboundLocalError)
        numbers.update(new_vals)
        for val in new_vals:
            press(val)

    press(0)
    return sum(numbers)


answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
assert answer == 41811222
