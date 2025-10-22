from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os
import json
from datetime import datetime, timedelta

app = FastAPI(
    title="Crypto AI Analysis API",
    description="AI-powered cryptocurrency analysis for TradingView",
    version="1.0.0"
)

# CORS для TradingView
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class MarketData(BaseModel):
    symbol: str
    price: float
    rsi: float
    volume: float
    volatility: float
    trend: str
    timestamp: int

class AIAnalysis(BaseModel):
    sentiment: str
    confidence: float
    reasoning: str
    timestamp: str

# Кэш для оптимизации
analysis_cache = {}
CACHE_DURATION = 300  # 5 минут

@app.get("/")
async def root():
    return {
        "status": "Crypto AI API is running", 
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "health": "/health",
            "analyze": "/api/analyze (POST)"
        }
    }

@app.post("/api/analyze")
async def analyze_market(data: MarketData):
    try:
        cache_key = f"{data.symbol}_{data.timestamp // 300000}"
        
        # Проверка кэша
        if cache_key in analysis_cache:
            cache_time = analysis_cache[cache_key]['timestamp']
            if datetime.now() - cache_time < timedelta(seconds=CACHE_DURATION):
                print(f"Using cached analysis for {data.symbol}")
                return analysis_cache[cache_key]['analysis']
        
        # Получаем анализ
        analysis = await get_ai_analysis(data)
        
        # Сохраняем в кэш
        analysis_cache[cache_key] = {
            'analysis': analysis,
            'timestamp': datetime.now()
        }
        
        print(f"New analysis for {data.symbol}: {analysis.sentiment} ({analysis.confidence})")
        return analysis
        
    except Exception as e:
        print(f"Analysis error: {e}")
        return await get_fallback_analysis(data)

async def get_ai_analysis(market_data: MarketData):
    """Анализ с помощью DeepSeek API"""
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    
    if not DEEPSEEK_API_KEY:
        print("DeepSeek API key not found, using fallback")
        return await get_fallback_analysis(market_data)
    
    prompt = f"""
    Проанализируй криптовалюту {market_data.symbol} для трейдинга:

    ДАННЫЕ:
    - Цена: {market_data.price}
    - RSI: {market_data.rsi:.1f}
    - Объем: {market_data.volume:.0f}
    - Волатильность: {market_data.volatility:.2f}%
    - Тренд: {market_data.trend}

    Дай ответ в JSON формате:
    {{
        "sentiment": "bullish|bearish|neutral",
        "confidence": 0.0-1.0,
        "reasoning": "краткое обоснование на русском"
    }}

    Будь точным и профессиональным.
    """
    
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": "Ты профессиональный крипто-аналитик. Анализируй технические данные и давай четкие торговые рекомендации. Отвечай ТОЛЬКО в JSON формате."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.1,
        "max_tokens": 500
    }
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.deepseek.com/chat/completions",
                json=payload,
                headers=headers
            )
            
            if response.status_code != 200:
                print(f"DeepSeek API error: {response.status_code} - {response.text}")
                return await get_fallback_analysis(market_data)
                
            result = response.json()
            ai_response = result["choices"][0]["message"]["content"]
            
            # Парсим JSON ответ
            try:
                analysis_data = json.loads(ai_response)
                
                return AIAnalysis(
                    sentiment=analysis_data["sentiment"],
                    confidence=analysis_data["confidence"],
                    reasoning=analysis_data["reasoning"],
                    timestamp=datetime.now().isoformat()
                )
            except json.JSONDecodeError:
                print(f"JSON parse error: {ai_response}")
                return await get_fallback_analysis(market_data)
            
    except Exception as e:
        print(f"DeepSeek API request failed: {e}")
        return await get_fallback_analysis(market_data)

async def get_fallback_analysis(market_data: MarketData):
    """Резервный анализ на основе технических индикаторов"""
    
    sentiment_score = 0.0
    
    # Анализ RSI
    if market_data.rsi < 30:
        sentiment_score += 0.8
        rsi_reason = "RSI oversold"
    elif market_data.rsi > 70:
        sentiment_score -= 0.8
        rsi_reason = "RSI overbought"
    else:
        rsi_reason = "RSI neutral"
    
    # Анализ тренда
    if market_data.trend == "bullish":
        sentiment_score += 0.6
        trend_reason = "Bullish trend"
    elif market_data.trend == "bearish":
        sentiment_score -= 0.6
        trend_reason = "Bearish trend"
    else:
        trend_reason = "No clear trend"
    
    # Анализ объема
    volume_factor = 0.0
    if market_data.volume > 1000000:
        volume_factor = 0.3
        volume_reason = "High volume"
    else:
        volume_reason = "Normal volume"
    
    if market_data.trend == "bullish":
        sentiment_score += volume_factor
    elif market_data.trend == "bearish":
        sentiment_score -= volume_factor
    
    # Определяем sentiment и confidence
    if sentiment_score > 0.3:
        sentiment = "bullish"
        confidence = min(sentiment_score + 0.2, 0.9)
    elif sentiment_score < -0.3:
        sentiment = "bearish"
        confidence = min(abs(sentiment_score) + 0.2, 0.9)
    else:
        sentiment = "neutral"
        confidence = 0.5
    
    reasoning = f"Fallback: {rsi_reason}, {trend_reason}, {volume_reason}. Volatility: {market_data.volatility:.1f}%"
    
    return AIAnalysis(
        sentiment=sentiment,
        confidence=confidence,
        reasoning=reasoning,
        timestamp=datetime.now().isoformat()
    )

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "cache_size": len(analysis_cache),
        "environment": "production"
    }

@app.get("/test")
async def test_endpoint():
    """Тестовый endpoint для проверки"""
    test_data = MarketData(
        symbol="BTCUSDT",
        price=50000.0,
        rsi=45.0,
        volume=1000000.0,
        volatility=2.5,
        trend="bullish",
        timestamp=int(datetime.now().timestamp())
    )
    
    return await analyze_market(test_data)

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)