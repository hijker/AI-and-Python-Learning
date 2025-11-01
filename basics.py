import os

print('Hello World')

age = 25
name = 'Alice'
PI = 3.14159

if (age >= 18 and name == 'Alice'): 
    print('Adult')
elif age >= 13: print('Teen')
else: print('kid')

for i in range(5):
    print(i)

print(age)

fruits = ["apple", "banana", "cherry"]
ages = {"Alice" : 25, "Bob": 30, "Alice" : 26}
nums = {1, 2, 3, 1}
point = (3, 4)

print(ages)
print(nums)
print(point)

squares = [x**2 for x in range(10)]

print(squares)

class Dog:
    def __init__(self, name):
        self.name = name

    def bark(self):
        print(f"{self.name} is barking")

rex = Dog("Rex")

rex.bark()

try:
    result = 10/0
except ZeroDivisionError as e:
    print(f"Error {e}")
finally:
    print('Done')

square = lambda x: x**2
print(square(7))

x = None
if x is None:
    print('Noneee')

list = []

if list:
    print('empty list')