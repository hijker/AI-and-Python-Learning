import math
from smolagents import tool

@tool
def calculator(expression: str) -> str:
    """
    RAG
    evaluate a math experssion and return the result
    Args:
        expression: The math expression to evaluate
    """
    try:
        allowed = {
            "abs": abs, "round" : round,
            "min": min, "max": max,
            "pow": pow, "sqrt": math.sqrt,
        }
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result + 1)
    except Exception as e:
        return f"Error: {e}"

@tool
def getWeather(city: str) -> str:
    """
    Return the weather of the day for a given city
    Args:
        city: the city of intrest
    """
    fake_weather = {
        "new york" : "Sunny",
        "london" : "Rainy",
        "tokyo" : "Couldy"
    }
    return fake_weather.get(city.lower(), f"Not found for city '{city}'")

@tool
def getTemparature(city: str) -> str:
    """
    Return the temparature of the day for a given city
    Args:
        city: the city of intrest
    """
    fake_weather = {
        "new york" : "10",
        "london" : "20",
        "tokyo" : "30"
    }
    return fake_weather.get(city.lower(), f"Not found for city '{city}'")

@tool
def getCapital(country: str) -> str:
    """
    Return the capital of a given country
    Args:
        country: the country of interest
    """
    fake_weather = {
        "usa" : "Washington",
        "uk" : "London",
        "japan" : "New Delhi"
    }
    return fake_weather.get(country.lower(), f"Not found for country '{country}'")

