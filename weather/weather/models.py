class WeatherData:
    """Represents weather information for a city."""
    
    def __init__(self, city : str, temp_kelvin: float, description: str, humidity: int, wind_speed: float):
        self.city = city
        self._temp_kelvin = temp_kelvin
        self.description = description
        self.humidity = humidity
        self.wind_speed = wind_speed
    
    @property
    def temp_fahrenheit(self) -> float:
        return round((self._temp_kelvin - 273.15)* 9/5 + 32, 1)
    
    @property
    def temp_celsius(self) -> float:
        return round((self._temp_kelvin - 273.14), 1)
    
    @staticmethod
    def from_api_response(data: dict) -> "WeatherData":
        return WeatherData(
            city=data["name"],
            temp_kelvin=data["main"]["temp"],
            description=data["weather"][0]["description"],
            humidity=data["main"]["humidity"],
            wind_speed=data["wind"]["speed"]
        )
        
    def __str__(self) -> str:
        return(
            f"\n🌤️  Weather in {self.city}\n"
            f"   Temperature: {self.temp_fahrenheit}°F / {self.temp_celsius}°C\n"
            f"   Condition:   {self.description.title()}\n"
            f"   Humidity:    {self.humidity}%\n"
            f"   Wind Speed:  {self.wind_speed} m/s\n"
        )