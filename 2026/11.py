from aocd.models import Puzzle

YEAR = 2026
DAY = 11

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, acc=2026):
    for line in data.splitlines():
        if "if" in line:
            line += " else acc"
        acc = eval(line.split("=")[1])
    return acc


example_answer = a(puzzle.examples[0].input_data)
print(f"Example answer: {example_answer} (expecting: {3545})")
assert example_answer == 3545
answer = a(puzzle.input_data)
print("a:", answer)
puzzle.answer_a = answer


# Part b
def b(data):
    ids = [2026]
    for line in data.splitlines()[::-1]:
        expr, *cond = line.split("=")[1].split("if")
        if cond:
            cond = cond.pop().split(" ")[-2:]
            cond[1] = int(cond[1])
        else:
            cond = False
        if "acc +" in expr:
            n = int(expr.split("acc +")[-1])
            tmp = [id_ - n for id_ in ids]
        elif "- acc" in expr:
            n = int(expr.split("- acc")[0])
            tmp = [n - id_ for id_ in ids]
        else:
            print("!!!")
        if cond:
            if cond[0] == "<":
                new = [t if t < cond[1] else id_ for id_, t in zip(ids, tmp)]
                new.extend(ids)
            else:
                new = [t if t > cond[1] else id_ for id_, t in zip(ids, tmp)]
                new.extend(ids)
        else:
            new = tmp
        ids = new
        ids = set(new)
        ids = list(ids)
        print(line, len(ids))
    print(ids)
    ids = set(ids)
    tmp = set()
    print(len(ids))
    for id_ in ids:
        if a(data, acc=id_) == 2026:
            tmp.add(id_)
    ids = tmp
    return len(set(ids))


"""
acc = acc + 48 if acc < 460
acc = 1538 - acc
acc = 2109 - acc if acc > 1055
acc = acc + 513
acc = acc + -8 if acc > 1554
acc = 3937 - acc
acc = 4773 - acc if acc > 2385
acc = acc + 1 if acc > 2380
acc = 4765 - acc if acc < 2382
acc = acc + -1 if acc < 2384
acc = 4769 - acc if acc < 2385
acc = acc + -359"""

example_answer = b(puzzle.examples[0].input_data)
print(f"Example answer: {example_answer} (expecting: 40)")
assert example_answer == 40
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
