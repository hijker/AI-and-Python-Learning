import os
from dotenv import load_dotenv
from weather.client import WeatherClient
from weather.models import WeatherData

def main() :
    
    load_dotenv()
    
    API_KEY = os.getenv("WEATHER_KEY")
    
    client = WeatherClient(API_KEY)
    
    while True:
        print("\n--- Weather CLI ---")
        print("1. Get weather for a city")
        print("2. Compare multiple cities")
        print("3. Exit")

        choice = input("\nChoose : ").strip()
        
        if choice == "1":
            city = input("\nEnter city : ").strip()
            try:
                data = client.get_weather(city)
                weather = WeatherData.from_api_response(data)
                
                print(weather)
            except (ValueError, ConnectionError) as e:
                print(f"Error {e}")
        
        elif choice == "2":
            cities_input = input("Enter cities (comma-separated): ").strip()
            cities = [c.strip() for c in cities_input.split(",")]  # list comprehension!

            results = client.get_multiple(*cities)  # unpacking list into *args!

            for data in results:
                weather = WeatherData.from_api_response(data)
                print(weather)

        elif choice == "3":
            print("👋 Bye!")
            break

        else:
            print("❌ Invalid option, try again.")
            
if __name__ == "__main__":
    main()