
import time
import requests

from smolagents import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from huggingface_hub import HfApi

from curl_cffi import requests as curl_requests

# ==========================================
# 1. WEB SEARCH TOOL
# ==========================================

class WebSearchTool(Tool):

    name = "web_search"

    # description = (
    #     "Searches the internet for factual information, "
    #     "recent events, biographies, people and general topics."
    # )
    description = """
Searches the internet for general information and web content.

Use this tool for:
- Latest news and recent developments.
- Research on people, companies and technologies.
- General knowledge questions requiring web search.
- Finding information from websites.

DO NOT use this tool for current weather, temperature,
humidity or wind speed. Use weather_search for those requests.
"""

    inputs = {
        "query": {
            "type": "string",
            "description": "The topic or question to search for."
        }
    }

    output_type = "string"

    def __init__(self):
        self.search = DuckDuckGoSearchRun()
        super().__init__()

    def forward(self, query: str):

        if not query or not query.strip():
            return "Please provide a valid search query."

        for attempt in range(3):

            try:
                result = self.search.run(query.strip())

                if result:
                    return result

                return "No relevant search results found."

            except Exception as e:

                if attempt == 2:
                    return f"Web search unavailable: {str(e)}"

                time.sleep(2)

        return "Search unavailable."


# ==========================================
# 2. WEATHER TOOL
# ==========================================

class WeatherTool(Tool):

    name = "weather_search"

    # description = (
    #     "Gets current weather information for a given city, "
    #     "including temperature, humidity and wind speed."
    # )
    description = """
Retrieves real-time weather conditions for a specified city
using the Open-Meteo weather API.

Use this tool whenever the user asks about:
- Current weather or weather conditions.
- Current temperature.
- Humidity.
- Wind speed.
- Weather in a particular city.

Input must be a city name, such as Hyderabad, London or Delhi.

DO NOT use web_search for weather requests.
This tool returns temperature in Celsius, humidity in percentage
and wind speed in km/h.
"""

    inputs = {
        "city": {
            "type": "string",
            "description": "Name of the city."
        }
    }

    output_type = "object"

    def forward(self, city: str):

        if not city or not city.strip():
            return "Please provide a valid city name."

        try:

            # Step 1: Geocode the city
            geo_url = "https://geocoding-api.open-meteo.com/v1/search"

            geo_response = requests.get(
                geo_url,
                params={
                    "name": city.strip(),
                    "count": 1
                },
                timeout=15
            )

            geo_response.raise_for_status()

            locations = geo_response.json().get("results", [])

            if not locations:
                return f"Location not found: {city}"

            location = locations[0]

            latitude = location["latitude"]
            longitude = location["longitude"]

            # Step 2: Fetch current weather
            weather_url = "https://api.open-meteo.com/v1/forecast"

            response = requests.get(
                weather_url,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": (
                        "temperature_2m,"
                        "relative_humidity_2m,"
                        "wind_speed_10m"
                    )
                },
                timeout=15
            )

            response.raise_for_status()

            weather = response.json()["current"]

            return {
                    "city": location["name"],
                    "temperature": weather["temperature_2m"],
                    "humidity": weather["relative_humidity_2m"],
                    "wind_speed": weather["wind_speed_10m"],
                    "temperature_unit": "°C",
                    "wind_speed_unit": "km/h"
            }

        except requests.RequestException as e:
            return f"Weather API error: {str(e)}"

        except (KeyError, TypeError, ValueError) as e:
            return f"Unable to process weather information: {str(e)}"


# ==========================================
# 3. HUGGING FACE HUB TOOL
# ==========================================

# class HuggingFaceHubTool(Tool):

#     name = "huggingface_hub_search"

#     description = (
#         "Retrieves information about a Hugging Face model, "
#         "including its model ID, download count, likes "
#         "and pipeline type."
#     )

#     inputs = {
#         "model_id": {
#             "type": "string",
#             "description": (
#                 "Hugging Face model repository ID, "
#                 "such as google/gemma-2-2b."
#             )
#         }
#     }

#     output_type = "string"

#     def __init__(self):
#         self.api = HfApi()
#         super().__init__()

#     def forward(self, model_id: str):

#         if not model_id or not model_id.strip():
#             return "Please provide a valid Hugging Face model ID."

#         try:

#             info = self.api.model_info(
#                 repo_id=model_id.strip()
#             )

#             return (
#                 f"Model: {info.modelId}\n"
#                 f"Downloads: {info.downloads}\n"
#                 f"Likes: {info.likes}\n"
#                 f"Pipeline: {info.pipeline_tag}"
#             )

#         except Exception as e:

#             return (
#                 f"Unable to retrieve model information "
#                 f"for {model_id}: {str(e)}"
#             )

class HuggingFaceHubTool(Tool):

    name = "huggingface_hub_search"

    description = """
Retrieves factual metadata for a Hugging Face model repository.

Use this tool when the user asks about a model's:
- Model ID
- Download count
- Likes
- Pipeline type

The tool returns a dictionary.

Its exact keys are:
- status
- model_id
- download_count
- likes
- pipeline_type

Check the status field before using the result.
If status is success, use the returned values.
If status is error, explain that the information could not be retrieved.

Never invent or estimate missing model statistics.
Always include the actual retrieved values in your final answer.
"""

    inputs = {
        "model_id": {
            "type": "string",
            "description": (
                "Hugging Face model repository ID, "
                "such as google/gemma-2-2b."
            )
        }
    }

    output_type = "object"

    def __init__(self):
        super().__init__()

    def forward(self, model_id: str):

        if not model_id or not model_id.strip():
            return {
                "status": "error",
                "message": "Please provide a valid Hugging Face model ID."
            }

        model_id = model_id.strip()

        url = f"https://huggingface.co/api/models/{model_id}"

        for attempt in range(3):

            try:
                response = curl_requests.get(
                    url,
                    impersonate="chrome",
                    timeout=30
                )

                response.raise_for_status()

                data = response.json()

                return {
    "status": "success",
    "model_id": data.get("modelId", model_id),
    "download_count": data.get("downloads"),
    "likes": data.get("likes"),
    "pipeline_type": data.get("pipeline_tag")
}

            except Exception as e:

                if attempt == 2:
                    return {
                        "status": "error",
                        "model_id": model_id,
                        "message": (
                            f"Hugging Face API unavailable "
                            f"after 3 attempts: {str(e)}"
                        )
                    }

                time.sleep(2 * (attempt + 1))
        # def forward(self, model_id: str):

        #     if not model_id or not model_id.strip():
        #         return "Please provide a valid Hugging Face model ID."

        #     url = (
        #         "https://huggingface.co/api/models/"
        #         + model_id.strip()
        #     )

        #     for attempt in range(3):

        #         try:

        #             response = curl_requests.get(
        #                 url,
        #                 impersonate="chrome",
        #                 timeout=30
        #             )

        #             response.raise_for_status()

        #             data = response.json()

        #             return (
        #                 f"Model: {data.get('modelId', model_id)}\n"
        #                 f"Downloads: {data.get('downloads', 'Unknown')}\n"
        #                 f"Likes: {data.get('likes', 'Unknown')}\n"
        #                 f"Pipeline: {data.get('pipeline_tag', 'Unknown')}"
        #             )

        #         except Exception as e:

        #             if attempt == 2:
        #                 return (
        #                     f"Hugging Face API unavailable after "
        #                     f"3 attempts: {str(e)}"
        #                 )

        #             time.sleep(2 * (attempt + 1))


        # def forward(self, model_id: str):


        #     if not model_id or not model_id.strip():
        #         return "Please provide a valid Hugging Face model ID."

        #     try:

        #         url = (
        #             "https://huggingface.co/api/models/"
        #             + model_id.strip()
        #         )

        #         response = curl_requests.get(
        #             url,
        #             impersonate="chrome",
        #             timeout=20
        #         )

        #         response.raise_for_status()

        #         data = response.json()

        #         return (
        #             f"Model: {data.get('modelId', model_id)}\n"
        #             f"Downloads: {data.get('downloads', 'Unknown')}\n"
        #             f"Likes: {data.get('likes', 'Unknown')}\n"
        #             f"Pipeline: {data.get('pipeline_tag', 'Unknown')}"
        #         )

        #     except Exception as e:

        #         return (
        #             f"Unable to retrieve model information "
        #             f"for {model_id}: {str(e)}"
        #         )


# ==========================================
# 4. INITIALIZE ALL TOOLS
# ==========================================

def get_tools():

    return [
        WebSearchTool(),
        WeatherTool(),
        HuggingFaceHubTool()
    ]
