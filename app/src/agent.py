"""
agent.py
Combines the volatility model (model_utils.forecast_volatility) with
real news (Finnhub) and an LLM (Gemini) that decides which tool(s) a
question needs, then writes a connected explanation - not a bulleted
list of separate facts.
"""

from datetime import datetime, timedelta

import requests
from google import genai
from google.genai import types

import config
from src.model_utils import forecast_volatility, load_model

_client = genai.Client(api_key=config.GEMINI_API_KEY)
_model, _feature_columns = load_model()


# ============================================================
# NEWS TOOL
# ============================================================
def search_news(ticker: str, days_back: int = 7) -> dict:
    api_key = config.FINNHUB_API_KEY
    today = datetime.now().strftime("%Y-%m-%d")
    week_ago = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    ticker_url = (f"https://finnhub.io/api/v1/company-news?symbol={ticker}"
                  f"&from={week_ago}&to={today}&token={api_key}")
    ticker_news = requests.get(ticker_url).json()

    market_url = f"https://finnhub.io/api/v1/news?category=general&token={api_key}"
    market_news = requests.get(market_url).json()

    ticker_headlines = [{"headline": n.get("headline", ""), "summary": n.get("summary", "")[:200]}
                         for n in ticker_news[:10]] if isinstance(ticker_news, list) else []
    market_headlines = [{"headline": n.get("headline", ""), "summary": n.get("summary", "")[:200]}
                         for n in market_news[:10]] if isinstance(market_news, list) else []

    return {"ticker": ticker, "ticker_news": ticker_headlines, "market_news": market_headlines}


# ============================================================
# VOLATILITY FORECAST TOOL WRAPPER
# ============================================================
def _forecast_tool_impl(ticker: str) -> dict:
    return forecast_volatility(ticker, model=_model, feature_columns=_feature_columns)


# ============================================================
# TOOL DECLARATIONS + AGENT
# ============================================================
_forecast_tool = types.FunctionDeclaration(
    name="forecast_volatility",
    description="Get the ML model's predicted forward volatility for a stock ticker",
    parameters={"type": "object", "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"]},
)
_news_tool = types.FunctionDeclaration(
    name="search_news",
    description="Get real, current news headlines for a stock ticker and the general market",
    parameters={"type": "object", "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"]},
)
_tools = types.Tool(function_declarations=[_forecast_tool, _news_tool])


def ask_agent(question: str) -> str:
    response = _client.models.generate_content(
        model=config.GEMINI_MODEL_NAME, contents=question,
        config=types.GenerateContentConfig(tools=[_tools]),
    )

    part = response.candidates[0].content.parts[0]
    if not hasattr(part, "function_call") or part.function_call is None:
        return response.text

    results_text = ""
    for part in response.candidates[0].content.parts:
        if hasattr(part, "function_call") and part.function_call:
            call = part.function_call
            ticker = call.args.get("ticker")

            if call.name == "forecast_volatility":
                r = _forecast_tool_impl(ticker)
                if "error" in r:
                    results_text += f"\n[Model forecast FAILED]: {r['error']}\n"
                else:
                    results_text += f"\n[Model forecast]: {r}\n"

            elif call.name == "search_news":
                r = search_news(ticker)
                headlines = ([h["headline"] for h in r["ticker_news"]] +
                             [h["headline"] for h in r["market_news"]])
                results_text += f"\n[News candidates]: {headlines}\n"

    synthesis_prompt = f"""Question: {question}

Data gathered:{results_text}

Write a clear, connected explanation - NOT a bulleted list of separate facts.
1. State the model's forecast and whether it expects volatility to rise or fall.
2. Pick the news item(s) that most plausibly EXPLAIN that specific number -
   reason about WHY that news would push volatility in the direction the
   model predicts. If no news clearly explains it, say so honestly.
3. Write this as flowing prose that connects cause (news) to effect
   (predicted number), not as two separate unconnected sections.
If the model forecast failed (invalid ticker etc.), say so clearly and
do not fabricate a number."""

    final = _client.models.generate_content(model=config.GEMINI_MODEL_NAME,
                                             contents=synthesis_prompt)
    return final.text


def ask_about_v2(ticker: str) -> str:
    return ask_agent(f"Give me the volatility forecast and recent news for {ticker}")
