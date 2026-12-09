from aocd.models import Puzzle

YEAR = 2026
DAY = 9

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
class Tile:

    def __init__(self, coord, type_):
        self._coord = coord
        self._type = type_
        self._connections = None
        self._update_connections()

    @property
    def coord(self):
        return self._coord

    @property
    def right(self):
        return self._coord + 1

    @property
    def up(self):
        return self._coord - 1j

    @property
    def left(self):
        return self._coord - 1

    @property
    def down(self):
        return self._coord + 1j

    @property
    def neighbours(self):
        return {self.right, self.up, self.left, self.down}

    @property
    def type(self):
        return self._type

    @type.setter
    def type(self, _type):
        self._type = _type
        self._update_connections()

    @property
    def connections(self):
        return self._connections

    @connections.setter
    def connections(self, connections):
        if len(connections) > 4:
            raise ValueError(f"Too many connections: {len(connections)}")
        if len(connections | set([self.right, self.up, self.left, self.down])) > 4:
            raise ValueError(f"Non-neighbour connections!")
        self._update_type(connections)
        self._update_connections()

    def _update_connections(self):
        match self._type:
            case "#":
                self._connections = frozenset()
            case ".":
                self._connections = frozenset([self.left, self.up, self.right, self.down])
            case "|":
                self._connections = frozenset([self.up, self.down])
            case "-":
                self._connections = frozenset([self.left, self.right])
            case "F":
                self._connections = frozenset([self.down, self.right])
            case "7":
                self._connections = frozenset([self.down, self.left])
            case "L":
                self._connections = frozenset([self.up, self.right])
            case "J":
                self._connections = frozenset([self.up, self.left])
            case _:
                raise ValueError(f"Unsupported type for connections: {self._type}")

    def _update_type(self, connections):
        if connections == {}:
            self._type = "#"
        elif connections == {self.left, self.up, self.right, self.down}:
            self._type = "."
        elif connections == {self.up, self.down}:
            self._type = "|"
        elif connections == {self.left, self.right}:
            self._type = "-"
        elif connections == {self.down, self.right}:
            self._type = "F"
        elif connections == {self.down, self.left}:
            self._type = "7"
        elif connections == {self.up, self.right}:
            self._type = "L"
        elif connections == {self.up, self.left}:
            self._type = "J"
        else:
            raise ValueError(f"Unsupported connections: {connections}")

    def __repr__(self):
        return self._type


def print_grid(coords, width, height):
    for y in range(height):
        for x in range(width):
            print(coords[x + y * 1j], end="")
        print("")


def a(data):
    coords = dict()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            coord = x + y * 1j
            coords[coord] = Tile(coord, c)
        width = x + 1
    height = y + 1
    # Add border of obstructions
    for x in range(-1, width + 1):
        left_border_coord = x - 1j
        right_border_coord = x + height * 1j
        coords[left_border_coord] = Tile(left_border_coord, "#")
        coords[right_border_coord] = Tile(right_border_coord, "#")
    for y in range(-1, height + 1):
        upper_border_coord = -1 + y * 1j
        lower_border_coord = width + y * 1j
        coords[upper_border_coord] = Tile(upper_border_coord, "#")
        coords[lower_border_coord] = Tile(lower_border_coord, "#")
    # ...
    updated = True
    while updated:
        updated = False
        for y in range(height):
            for x in range(width):
                tile = coords[x + y * 1j]
                if tile.type == ".":
                    new_connections = set()
                    nbr_negih_damaged = 0
                    for neighbour in tile.neighbours:
                        if tile.coord in coords[neighbour].connections:
                            new_connections.add(neighbour)
                        if neighbour.type == ".":
                            nbr_negih_damaged += 1
                    if len(new_connections) == 2:
                        tile.connections = new_connections
                        updated = True
                    elif len(new_connections) == 3:

    print_grid(coords, width, height)
    breakpoint()
    # Don't forget not to include the border in the result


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
