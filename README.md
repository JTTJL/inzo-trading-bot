# inzo-trading-bot
import sqlite3
import asyncio
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.utils.keyboard import InlineKeyboardBuilder

# ==========================================
# 1. إعدادات النظام ومعرفات المطور
# ==========================================
BOT_TOKEN = "8887931539:AAFnJwDshdl-lxfaOCkRsIUaCIS36IK44ao"
ADMIN_TELEGRAM_ID = 6476570226
ADMIN_USERNAME = "@P963P"
WEB_APP_URL = "http://127.0.0.1:8000"  # رابط السيرفر المحلي أو رابط المنصة السحابية لاحقاً

DB_FILE = "inzo_pro_platform.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            telegram_id INTEGER PRIMARY KEY,
            balance REAL DEFAULT 1000.0,
            ai_trading_active INTEGER DEFAULT 0,
            binance_api_key TEXT,
            binance_secret_key TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ==========================================
# 2. محرك إدارة المخاطر المتقدم (Risk Engine)
# ==========================================
class RiskManagementEngine:
    @staticmethod
    def calculate_risk_parameters(current_price: float, strategy_signal: str, risk_percentage: float = 0.02) -> Dict[str, float]:
        if strategy_signal == "BUY":
            stop_loss = current_price * (1 - risk_percentage)
            take_profit = current_price * (1 + (risk_percentage * 2))
        elif strategy_signal == "SELL":
            stop_loss = current_price * (1 + risk_percentage)
            take_profit = current_price * (1 - (risk_percentage * 2))
        else:
            stop_loss = 0.0
            take_profit = 0.0
        
        return {
            "stop_loss": round(stop_loss, 4),
            "take_profit": round(take_profit, 4)
        }

# ==========================================
# 3. محرك الذكاء الاصطناعي (10 استراتيجيات)
# ==========================================
class AITradingEngine:
    def __init__(self, data: pd.DataFrame):
        self.data = data

    def strategy_rsi(self) -> str:
        delta = self.data['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]
        if current_rsi < 30: return "BUY"
        elif current_rsi > 70: return "SELL"
        return "HOLD"

    def strategy_ma_crossover(self) -> str:
        short_ma = self.data['close'].rolling(window=50).mean().iloc[-1]
        long_ma = self.data['close'].rolling(window=200).mean().iloc[-1]
        if short_ma > long_ma: return "BUY"
        elif short_ma < long_ma: return "SELL"
        return "HOLD"

    def strategy_bollinger_bands(self) -> str:
        rolling_mean = self.data['close'].rolling(window=20).mean()
        rolling_std = self.data['close'].rolling(window=20).std()
        upper_band = rolling_mean + (rolling_std * 2.0)
        lower_band = rolling_mean - (rolling_std * 2.0)
        current_price = self.data['close'].iloc[-1]
        if current_price <= lower_band.iloc[-1]: return "BUY"
        elif current_price >= upper_band.iloc[-1]: return "SELL"
        return "HOLD"

    def strategy_macd(self) -> str:
        exp1 = self.data['close'].ewm(span=12, adjust=False).mean()
        exp2 = self.data['close'].ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        if macd.iloc[-1] > signal.iloc[-1]: return "BUY"
        elif macd.iloc[-1] < signal.iloc[-1]: return "SELL"
        return "HOLD"

    def strategy_stochastic(self) -> str:
        low_min = self.data['low'].rolling(window=14).min()
        high_max = self.data['high'].rolling(window=14).max()
        k = 100 * ((self.data['close'] - low_min) / (high_max - low_min))
        d = k.rolling(window=3).mean()
        if k.iloc[-1] < 20 and k.iloc[-1] > d.iloc[-1]: return "BUY"
        elif k.iloc[-1] > 80 and k.iloc[-1] < d.iloc[-1]: return "SELL"
        return "HOLD"

    def strategy_vwap(self) -> str:
        v = self.data['volume']
        tp = (self.data['high'] + self.data['low'] + self.data['close']) / 3
        vwap = (tp * v).cumsum() / v.cumsum()
        current_price = self.data['close'].iloc[-1]
        if current_price > vwap.iloc[-1]: return "BUY"
        elif current_price < vwap.iloc[-1]: return "SELL"
        return "HOLD"

    def strategy_supertrend(self) -> str:
        hl2 = (self.data['high'] + self.data['low']) / 2
        atr = (self.data['high'] - self.data['low']).rolling(window=10).mean()
        lower_basic = hl2 - (2 * atr)
        upper_basic = hl2 + (2 * atr)
        current_close = self.data['close'].iloc[-1]
        if current_close > lower_basic.iloc[-1]: return "BUY"
        elif current_close < upper_basic.iloc[-1]: return "SELL"
        return "HOLD"

    def strategy_ichimoku(self) -> str:
        nine_high = self.data['high'].rolling(window=9).max()
        nine_low = self.data['low'].rolling(window=9).min()
        conversion_line = (nine_high + nine_low) / 2
        current_price = self.data['close'].iloc[-1]
        if current_price > conversion_line.iloc[-1]: return "BUY"
        elif current_price < conversion_line.iloc[-1]: return "SELL"
        return "HOLD"

    def strategy_momentum(self) -> str:
        roc = self.data['close'].pct_change(periods=10).iloc[-1]
        if roc > 0.02: return "BUY"
        elif roc < -0.02: return "SELL"
        return "HOLD"

    def strategy_ml_ensemble(self) -> str:
        recent_returns = self.data['close'].pct_change().tail(5)
        positive_moves = (recent_returns > 0).sum()
        if positive_moves >= 4: return "BUY"
        elif positive_moves <= 1: return "SELL"
        return "HOLD"

    def execute_ai_consensus(self) -> Dict[str, Any]:
        signals = {
            "RSI": self.strategy_rsi(),
            "MA_Crossover": self.strategy_ma_crossover(),
            "Bollinger_Bands": self.strategy_bollinger_bands(),
            "MACD": self.strategy_macd(),
            "Stochastic": self.strategy_stochastic(),
            "VWAP": self.strategy_vwap(),
            "SuperTrend": self.strategy_supertrend(),
            "Ichimoku": self.strategy_ichimoku(),
            "Momentum": self.strategy_momentum(),
            "ML_Ensemble": self.strategy_ml_ensemble()
        }
        
        buy_votes = list(signals.values()).count("BUY")
        sell_votes = list(signals.values()).count("SELL")
        hold_votes = list(signals.values()).count("HOLD")
        total_strategies = len(signals)
        
        final_decision = "HOLD"
        confidence_score = (max(buy_votes, sell_votes) / total_strategies) * 100
        
        if buy_votes > sell_votes and buy_votes >= 6:
            final_decision = "BUY"
        elif sell_votes > buy_votes and sell_votes >= 6:
            final_decision = "SELL"
            
        current_price = self.data['close'].iloc[-1]
        risk_params = RiskManagementEngine.calculate_risk_parameters(current_price, final_decision)
            
        return {
            "decision": final_decision,
            "confidence": f"{confidence_score:.1f}%",
            "votes": {"BUY": buy_votes, "SELL": sell_votes, "HOLD": hold_votes},
            "risk_management": risk_params,
            "breakdown": signals
        }

# ==========================================
# 4. خادم الخلفية الشامل (FastAPI App)
# ==========================================
app = FastAPI(title="Inzo Pro Unified Trading System", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class MarketData(BaseModel):
    symbol: str
    prices: List[float]
    highs: List[float]
    lows: List[float]
    volumes: List[float]

class BinanceLink(BaseModel):
    telegram_id: int
    api_key: str
    secret_key: str

@app.get("/", response_class=HTMLResponse)
def serve_mini_app():
    return """
    <!DOCTYPE html>
    <html lang="ar" dir="rtl">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>منصة إنزو - Inzo Pro Trading</title>
        <script src="https://cdn.tailwindcss.com"></script>
    </head>
    <body class="bg-slate-950 text-white font-sans p-4">
        <div class="max-w-md mx-auto bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl mt-10">
            <h1 class="text-2xl font-bold text-cyan-400 mb-2">منصة إنزو الاحترافية</h1>
            <p class="text-slate-400 text-sm mb-6">التداول الذكي بالذكاء الاصطناعي (10 استراتيجيات متقدمة)</p>
            
            <div class="bg-slate-800/50 p-4 rounded-xl border border-slate-700 mb-6">
                <span class="text-xs text-slate-400">رصيد الحساب المتاح</span>
                <div class="text-3xl font-extrabold text-emerald-400">$1,000.00</div>
            </div>

            <div class="space-y-4">
                <button onclick="triggerAI()" class="w-full bg-cyan-600 hover:bg-cyan-500 font-bold py-3 rounded-xl transition shadow-lg shadow-cyan-900/50">
                    تشغيل التداول الآلي بالذكاء الاصطناعي 🤖
                </button>
                <div id="resultBox" class="hidden bg-slate-800 p-4 rounded-xl text-xs text-slate-300 border border-slate-700"></div>
            </div>
        </div>

        <script>
            async function triggerAI() {
                const box = document.getElementById('resultBox');
                box.classList.remove('hidden');
                box.innerHTML = "جاري تحليل السوق عبر الخوارزميات العشر...";
                
                const payload = {
                    symbol: "BTCUSDT",
                    prices: [60000, 60200, 60100, 60500, 60800, 61000, 60900, 61200, 61500, 61800, 61700, 62000, 62200, 62100, 62500, 62800, 63000, 62900, 63100, 63400, 63500, 63700, 63600, 63900, 64000, 64200, 64100, 64300, 64500, 64800],
                    highs: [60500, 60600, 60500, 60900, 61200, 61500, 61300, 61600, 61900, 62200, 62100, 62400, 62600, 62500, 62900, 63200, 63500, 63300, 63600, 63900, 64000, 64100, 64000, 64300, 64500, 64700, 64600, 64800, 65000, 65200],
                    lows: [59800, 60000, 59900, 60200, 60600, 60800, 60700, 61000, 61200, 61500, 61400, 61800, 62000, 61900, 62200, 62500, 62800, 62600, 62900, 63100, 63300, 63500, 63400, 63700, 63800, 64000, 63900, 64100, 64300, 64500],
                    volumes: [100, 150, 120, 200, 250, 300, 220, 280, 310, 400, 350, 420, 450, 390, 480, 500, 530, 490, 510, 550, 580, 600, 590, 620, 650, 680, 670, 700, 720, 750]
                };

                try {
                    let response = await fetch('/api/ai-trade', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(payload)
                    });
                    let data = await response.json();
                    box.innerHTML = `<b>القرار النهائي:</b> <span class="text-cyan-400">${data.ai_result.decision}</span><br>` +
                                    `<b>نسبة الثقة:</b> ${data.ai_result.confidence}<br>` +
                                    `<b>وقف الخسارة:</b> ${data.ai_result.risk_management.stop_loss}<br>` +
                                    `<b>جني الأرباح:</b> ${data.ai_result.risk_management.take_profit}`;
                } catch (e) {
                    box.innerHTML = "حدث خطأ أثناء الاتصال بالمحرك.";
                }
            }
        </script>
    </body>
    </html>
    """

@app.post("/api/ai-trade")
def run_ai_trade(data: MarketData):
    if len(data.prices) < 20:
        raise HTTPException(status_code=400, detail="بيانات السوق غير كافية.")
    
    df = pd.DataFrame({
        'open': data.prices,
        'high': data.highs,
        'low': data.lows,
        'close': data.prices,
        'volume': data.volumes
    })
    
    engine = AITradingEngine(df)
    result = engine.execute_ai_consensus()
    
    return {"symbol": data.symbol, "ai_result": result}

@app.post("/api/link-binance")
def link_binance(data: BinanceLink):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO users (telegram_id, binance_api_key, binance_secret_key) 
        VALUES (?, ?, ?)
        ON CONFLICT(telegram_id) DO UPDATE SET 
        binance_api_key=excluded.binance_api_key, 
        binance_secret_key=excluded.binance_secret_key
    ''', (data.telegram_id, data.api_key, data.secret_key))
    conn.commit()
    conn.close()
    return {"status": "success", "message": "تم ربط مفاتيح باينانس بنجاح"}

# ==========================================
# 5. بوت تليجرام المدمج (Aiogram Bot)
# ==========================================
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("INSERT OR IGNORE INTO users (telegram_id) VALUES (?)", (message.from_user.id,))
    conn.commit()
    conn.close()

    builder = InlineKeyboardBuilder()
    builder.row(types.InlineKeyboardButton(
        text="🚀 فتح منصة إنزو (Inzo Pro Mini App)",
        web_app=types.WebAppInfo(url=WEB_APP_URL)
    ))
    
    await message.answer(
        f"أهلاً بك في النظام المالي المركزي لمنصة **Inzo**.\n"
        f"المطور المسؤول: {ADMIN_USERNAME} (ID: {ADMIN_TELEGRAM_ID})\n\n"
        "تم تفعيل محرك الذكاء الاصطناعي بنجاح (10 استراتيجيات تداول نشطة).\n"
        "انقر على الزر أدناه لبدء التداول الفوري:",
        reply_markup=builder.as_markup(),
        parse_mode="Markdown"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("inzo_pro_platform:app", host="127.0.0.1", port=8000, reload=True)
