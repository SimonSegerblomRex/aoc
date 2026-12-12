from dataclasses import dataclass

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
@dataclass
class Range:
    lo: int
    hi: int

    @property
    def len(self):
       return self.hi - self.lo + 1

    def lhs(self, n, comp, lim):
        match comp:
            case "<":
                tmp_lo = self.lo - n
                tmp_hi = self.hi - n
                tmp = []
                if tmp_lo < lim:
                    tmp.append(Range(tmp_lo, min(tmp_hi, lim - 1)))
                if self.hi >= lim:
                    tmp.append(Range(max(self.lo, lim), self.hi))
                return tmp
            case ">":
                tmp_lo = self.lo - n
                tmp_hi = self.hi - n
                tmp = []
                if tmp_hi > lim:
                    tmp.append(Range(max(tmp_lo, lim + 1), tmp_hi))
                if self.lo <= lim:
                    tmp.append(Range(self.lo, min(self.hi, lim)))
                return tmp
            case _:
                return [Range(self.lo - n, self.hi - n)]

    def rhs(self, n, comp, lim):
        match comp:
            case "<":
                tmp_lo = n - self.hi
                tmp_hi = n - self.lo
                tmp = []
                if tmp_lo < lim:
                    tmp.append(Range(tmp_lo, min(tmp_hi, lim - 1)))
                if self.hi >= lim:
                    tmp.append(Range(max(self.lo, lim), self.hi))
                return tmp
            case ">":
                tmp_lo = n - self.hi
                tmp_hi = n - self.lo
                tmp = []
                if tmp_hi > lim:
                    tmp.append(Range(max(tmp_lo, lim + 1), tmp_hi))
                if self.lo <= lim:
                    tmp.append(Range(self.lo, min(self.hi, lim)))
                return tmp
            case _:
                return [Range(n - self.hi, n - self.lo)]

    def __lt__(self, other):
        if self.lo == other.lo:
            return self.hi < other.hi
        return self.lo < other.lo


def reduce(ranges):
    ranges = sorted(ranges)
    out = [ranges.pop(0)]
    for r in ranges:
        if r.hi > out[-1].hi:
            if r.lo <= out[-1].hi + 1:
                out[-1].hi = r.hi
            else:
                out.append(r)
    return out


def b(data):
    ranges = [Range(2026, 2026)]
    for line in data.splitlines()[::-1]:
        expr, *cond = line.split("=")[1].split("if")
        if cond:
            cond = cond.pop().split(" ")[-2:]
            cond[1] = int(cond[1])
        else:
            cond = [False, 0]
        if "acc +" in expr:
            n = int(expr.split("acc +")[-1])
            tmp = []
            for r in ranges:
                tmp.extend(r.lhs(n, cond[0], cond[1]))
        else:
            n = int(expr.split("- acc")[0])
            tmp = []
            for r in ranges:
                tmp.extend(r.rhs(n, cond[0], cond[1]))
        ranges = tmp
        ranges = reduce(ranges)
    return sum(r.len for r in ranges)


example_answer = b(puzzle.examples[0].input_data)
print(f"Example answer: {example_answer} (expecting: 40)")
assert example_answer == 40
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
