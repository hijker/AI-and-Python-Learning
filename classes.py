class Animal:

    def __init__(self, name):
        self.name = name

    def eat(self):
        return f"{self.name} is Eating"

class Pet:
    def cuddle(self):
        return "Cuddling"

class Dog(Animal, Pet):
    def __init__(self, name, age, breed):
        super().__init__(name)
        self._age = age
        self.__breed = breed

rex = Dog("Rexs", 23, "Labador")
print(rex.cuddle())
print(rex.eat())
print(rex._age)
# print(rex.__breed)
# print(rex.__age)

