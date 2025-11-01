import json
import requests

class WeatherClient:
    
    BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self._cache = {}
        
    def get_weather(self, city: str, **kwargs) -> dict :
        if city.lower() in self._cache :
            print (f"using cache for city {city}")
            return self._cache[city.lower()]
        
        params = {
            "q" : city,
            "appid" : self.api_key,
            **kwargs
        }
        
        try:
            response = requests.get(self.BASE_URL, params=params)
            response.raise_for_status()
            data = response.json()
            
            self._cache[city.lower()] = data
            return data
        
        except requests.exceptions.HTTPError as e:
            if response.status_code == 404:
                raise ValueError(f"City {city} not found") from e
            raise
        except requests.exceptions.ConnectionError:
            raise ConnectionError(f"No internet connection")
    
    def get_multiple(self, *cities: str) -> list:
        results = []
        for city in cities:
            try:
                data = self.get_weather(city)
                results.append(data)
            except (ValueError, ConnectionError) as e:
                print(f"Error while fetching for {city} {e}")
        return results
    
    def save_to_file(self, data: dict, filename: str = "weather_output.json") -> None:
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
        print(f"File saved {filename}")