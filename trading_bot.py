import logging
import json
import time
import os
import sys
import subprocess
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

try:
    import yfinance as yf
except ImportError:
    yf = None

# Corrected Imports
# from config import Config  <-- REMOVED
from strategies.risk_manager import RiskManager
from strategies.order_executor import OrderExecutor, OrderSide, OrderStatus, PaperTradingExecutor, Order
from strategies.step_index_strategy import StepIndexStrategy
from strategies.xauusd_smc_strategy import XAUUSDSMCStrategy, SMCSignalType
from strategies.institutional_suite import InstitutionalStrategySuite, SuiteAction, SuiteTradeDecision
from strategies.boom_crash_anti_spike import BoomCrashAntiSpikeStrategy, AntiSpikeSignalType
from strategies.boom_crash_900_cooldown import BoomCrash900CooldownStrategy, BC900SignalType
from strategies.forex_multi_engine import ForexMultiEngineStrategy, ForexSignalType
from utils.news_filter import EconomicNewsFilter
from utils.retrainer import RetrainingManager
from auto_retrain import SpikeClassifier, RetrainScheduler

# Suppress Warnings
from strategy_engine import AIStrategy, EnsembleStrategy, TradeAction
from utils.data_loader import fetch_historical_data, save_data, fetch_data_mt5
from utils.monitoring import BotMonitor, TradeRecord
from models.lstm_model import TradingLSTM
from ai_model import ForexModel

from feature_engine import FeatureEngine

# Setup basic logging first (monitor will take over)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TradingBot:
    def __init__(self, config: dict):
        self.config = config
        self.rejected_pairs = set()
        
        # Initialize Monitor first to capture startup events
        alert_config = config.get('alerts', {})
        self.monitor = BotMonitor(
            log_dir="logs",
            alert_config=alert_config
        )
        
        self.monitor.logger.info("Initializing Trading Bot...")
        
        # Market settings
        self.market_type = config.get('bot', {}).get('market_type', 'forex')
        self.symbols = list(config.get('markets', {}).get(self.market_type, {}).get('symbols', []))
        bc900_cfg = config.get('boom_crash_900', {})
        if bool(bc900_cfg.get('enabled', False)):
            for bc_sym in bc900_cfg.get('symbols', ['Boom 900 Index', 'Crash 900 Index']):
                if bc_sym not in self.symbols:
                    self.symbols.append(bc_sym)
        
        # Components
        from strategies.risk_manager import RiskParameters
        risk_config = config.get('risk', {})
        self.daily_profit_target = float(risk_config.get('daily_profit_target', 0.0))
        self.daily_loss_limit = float(risk_config.get('daily_loss_limit', 0.0))
        risk_params = RiskParameters(
            max_daily_loss_pct=risk_config.get('max_daily_loss_pct', 0.02),
            stop_loss_pct=risk_config.get('stop_loss_pct', 0.02),
            take_profit_pct=risk_config.get('take_profit_pct', 0.04),
            max_open_positions=risk_config.get('max_open_positions', 3),
            min_confidence=risk_config.get('min_confidence', 0.55)
        )
        self.risk_manager = RiskManager(risk_params)
        
        # Order Executor
        if config.get('bot', {}).get('paper_trading', True):
            self.executor = PaperTradingExecutor(initial_capital=config.get('bot', {}).get('initial_capital', 10000))
        elif config.get('bot', {}).get('market_type') == 'iqoption' and config.get('brokers', {}).get('iqoption', {}).get('enabled'):
            from strategies.order_executor import IQOptionExecutor
            iq_cfg = config.get('brokers', {}).get('iqoption', {})
            
            # Extract proxy if it exists
            proxy_cfg = None
            if iq_cfg.get('proxy_host') and iq_cfg.get('proxy_port'):
                proxy_url = f"http://{iq_cfg['proxy_user']}:{iq_cfg['proxy_pass']}@{iq_cfg['proxy_host']}:{iq_cfg['proxy_port']}" if iq_cfg.get('proxy_user') else f"http://{iq_cfg['proxy_host']}:{iq_cfg['proxy_port']}"
                proxy_cfg = {"http": proxy_url, "https": proxy_url}
                
            self.executor = IQOptionExecutor(
                email=iq_cfg['email'], 
                password=iq_cfg['password'], 
                account_type=iq_cfg.get('account_type', 'PRACTICE'),
                proxy=proxy_cfg,
                expiration_minutes=config.get('bot', {}).get('expiration_time_minutes', 2)
            )
            self.monitor.logger.info("Using IQ Option Executor")
        elif config.get('brokers', {}).get('deriv', {}).get('enabled'):
            from strategies.deriv_executor import DerivExecutorSync
            deriv_cfg = config.get('brokers', {}).get('deriv', {})
            self.executor = DerivExecutorSync(api_token=deriv_cfg['api_token'], server=deriv_cfg.get('server', 'demo'))
            self.monitor.logger.info("Using Deriv Executor")
        else:
            from strategies.order_executor import MT5Executor
            mt5_cfg = config.get('brokers', {}).get('mt5', {})
            self.executor = MT5Executor(login=int(mt5_cfg['login']), password=mt5_cfg['password'], server=mt5_cfg['server']) 
        
        # Model and Preprocessor Setup for Ensemble

        
        # Model and Preprocessor Setup for Ensemble
        # Note: LSTM input_size must match the number of features generated by FeatureEngine (currently 57)
        self.preprocessors = {
            'lstm': FeatureEngine(),
            'xgboost': FeatureEngine(),
            'transformer': FeatureEngine()
        }
        
        # Initialize Retrainer (must be done before loading models to handle initial training triggers)
        self.retrainer = RetrainingManager(accuracy_threshold=0.55, min_trades=20)
        
        # Initial training queue to avoid freezing system with parallel processes
        self.initial_training_queue = []
        self.initial_training_thread_running = False
        
        # Load models for EACH symbol (skip legacy ML loading for dedicated Forex 4-Engine Portfolio)
        fx_port_cfg = config.get('forex_portfolio', {})
        fx_port_enabled = bool(fx_port_cfg.get('enabled', False))
        bc900_enabled = bool(config.get('boom_crash_900', {}).get('enabled', False))
        self.models = {}
        for symbol in self.symbols:
            if fx_port_enabled and symbol.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS:
                self.monitor.logger.info(f"[{symbol}] Managed by 7-Pair / 12-Engine Verified Forex Portfolio (skipping legacy ML models).")
                self.models[symbol] = {}
                continue
            if bc900_enabled and symbol.upper() in BoomCrash900CooldownStrategy.SUPPORTED_SYMBOLS:
                self.monitor.logger.info(f"[{symbol}] Managed by Boom/Crash 900 BB-Cooldown Engine (skipping legacy ML models).")
                self.models[symbol] = {}
                continue
            self.monitor.logger.info(f"Loading models for {symbol}...")
            self.models[symbol] = {
                'lstm': self._load_model('lstm', symbol),
                'transformer': self._load_model('transformer', symbol),
                'xgboost': self._load_model('xgboost', symbol)
            }
            
        self.seq_length = config.get('bot', {}).get('seq_length', 30)
        self.trading_interval = config.get('bot', {}).get('trading_interval_seconds', 60)
        
        # Strategy
        strategy_name = config.get('model', {}).get('strategy', 'ai')
        if strategy_name == 'ensemble':
            self.strategy = EnsembleStrategy(config)
            self.monitor.logger.info("Using Ensemble Strategy (weighted average)")
        elif strategy_name == 'any_strong_signal':
            from strategy_engine import AnyStrongSignalStrategy
            self.strategy = AnyStrongSignalStrategy(config)
            self.monitor.logger.info("Using Any Strong Signal Strategy (maximum flexibility)")
        else:
            self.strategy = AIStrategy(config)
            self.monitor.logger.info("Using AI Strategy")


        # State
        self.positions = {symbol: None for symbol in self.symbols}
        self.entry_prices = {symbol: None for symbol in self.symbols}
        self.position_candle_count = {symbol: 0 for symbol in self.symbols}
        self.oversold_lock = {symbol: False for symbol in self.symbols}
        self.post_loss_cooldowns = {symbol: None for symbol in self.symbols}
        self.post_trade_cooldowns = {symbol: None for symbol in self.symbols}
        self.consecutive_losses = {symbol: {'side': None, 'count': 0} for symbol in self.symbols}
        self.directional_cooldowns = {symbol: {'side': None, 'until': None} for symbol in self.symbols}
        self._load_cooldowns()
        self.h1_data_map = {}
        self.m30_data_map = {}
        self.m15_data_map = {}
        self.last_spike_peak = {symbol: None for symbol in self.symbols}
        self.last_prediction = {}
        self.step_index_strategy = StepIndexStrategy(config=self.config, logger=self.monitor.logger)
        self.xauusd_strategy = XAUUSDSMCStrategy(config=self.config)
        self.institutional_suite = InstitutionalStrategySuite(config=self.config)
        self.boom_crash_strategy = BoomCrashAntiSpikeStrategy(config=self.config, custom_logger=self.monitor.logger)
        self.bc900_strategy = BoomCrash900CooldownStrategy(config=self.config, custom_logger=self.monitor.logger)
        self.forex_portfolio = ForexMultiEngineStrategy(config=self.config, custom_logger=self.monitor.logger)
        self.news_filter = EconomicNewsFilter(config=self.config, custom_logger=self.monitor.logger)
        self.xauusd_active_signals = {}
        self.forex_active_signals = {}
        self.bc900_active_signals = {}
        self.daily_pnl = 0.0
        self.last_trade_day = datetime.now().date()
        self.trading_halted = False

        # Restore today's isolated FXBot PnL from MT5 deals so restarts never reset the daily loss shield
        if self.config.get('brokers', {}).get('mt5', {}).get('enabled', False) and not isinstance(self.executor, PaperTradingExecutor):
            try:
                import MetaTrader5 as mt5
                from datetime import timezone as _tz
                utc_now = datetime.now(_tz.utc)
                utc_start = utc_now.replace(hour=0, minute=0, second=0, microsecond=0)
                deals_today = mt5.history_deals_get(utc_start, utc_now + timedelta(minutes=5))
                if deals_today:
                    fx_today_pnl = 0.0
                    for d in deals_today:
                        if getattr(d, 'entry', 0) == 1 and (
                            getattr(d, 'magic', 0) == 400100
                            or str(getattr(d, 'symbol', '')).upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS
                        ):
                            fx_today_pnl += float(d.profit) + float(getattr(d, 'swap', 0.0)) + float(getattr(d, 'commission', 0.0))
                    if abs(fx_today_pnl) > 0.001:
                        self.forex_portfolio.set_daily_pnl(fx_today_pnl, now_utc=utc_now)
                        self.monitor.logger.info(
                            f"[FXBot] Restored today's UTC realized PnL from MT5: ${fx_today_pnl:+.2f} "
                            f"(Daily Loss Shield: -${self.forex_portfolio.daily_loss_limit:.2f})"
                        )
            except Exception as e:
                self.monitor.logger.debug(f"[FXBot] Could not restore today's MT5 PnL on startup: {e}")

        if self.news_filter.enabled:
            self.news_filter.refresh_if_needed()
        
        # ── Spike Classifier + Auto-Retrainer ──────────────────────────
        if self.market_type in ['synthetics', 'dual']:
            self.monitor.logger.info("[SPIKE GATE] Loading spike recovery classifier...")
            self.spike_classifier = SpikeClassifier()
            self.retrain_scheduler = RetrainScheduler(interval_hours=24)
            self.retrain_scheduler.start()
            self.monitor.logger.info("[AUTO-RETRAIN] 24-hour retraining scheduler started.")
        else:
            self.spike_classifier = None
            self.retrain_scheduler = None
        
        # Binary Options Martingale State
        self.martingale_multiplier = 1
        self.pending_binary_orders = {}
        

        # WebSocket Client for Real-Time Price Streaming
        self.websocket_client = None
        ws_config = config.get('websocket', {})
        if ws_config.get('enabled', False):
            if self.market_type == 'iqoption':
                from websocket_client import IQOptionWebSocketClient
                iq_cfg = config.get('brokers', {}).get('iqoption', {})
                self.websocket_client = IQOptionWebSocketClient(self.symbols, iq_cfg['email'], iq_cfg['password'])
                self.websocket_client.connect()
                self.monitor.logger.info("[SUCCESS] IQ Option WebSocket streaming enabled")
            else:
                from websocket_client import DerivWebSocketClient
                deriv_api_token = config.get('brokers', {}).get('deriv', {}).get('api_token')
                self.websocket_client = DerivWebSocketClient(self.symbols, api_token=deriv_api_token)
                self.websocket_client.connect()
                self.monitor.logger.info("[SUCCESS] Deriv WebSocket streaming enabled")
        else:
            self.monitor.logger.info("WebSocket disabled - using periodic HTTP polling only")
        
        self.monitor.logger.info(f"Bot initialized for {self.symbols} ({'Paper' if self.executor.paper_trading else 'LIVE'} trading)")
        
        try:
            account_info = self.executor.get_account()
            if 'cash' in account_info and account_info['cash'] is not None:
                self.monitor.logger.info(f"[BALANCE] Current Account Balance: ${account_info['cash']:.2f}")
        except Exception as e:
            self.monitor.logger.warning(f"Could not fetch account balance: {e}")

        # Load previous state
        self.load_state()
        # Reconcile with broker state
        self.reconcile_state()

    def load_state(self):
        """Load bot state from a file to resume operations."""
        state_file = 'state/bot_status.json'
        if not os.path.exists(state_file):
            self.monitor.logger.info("No previous state file found. Starting fresh.")
            return

        try:
            with open(state_file, 'r') as f:
                state = json.load(f)
            
            # Restore positions
            if 'positions' in state and state['positions']:
                self.monitor.logger.info("Restoring positions from state file...")
                for pos in state['positions']:
                    symbol = pos.get('symbol')
                    if symbol in self.symbols:
                        self.positions[symbol] = {
                            'qty': pos.get('qty'),
                            'side': pos.get('side'),
                            'order_id': pos.get('order_id', 'PAPER-1'),
                            'sl_price': pos.get('sl_price'),
                            'tp_price': pos.get('tp_price'),
                            'entry_price': pos.get('entry_price'),
                            'entry_time': time.time()
                        }
                        self.entry_prices[symbol] = pos.get('entry_price')
                        if isinstance(self.executor, PaperTradingExecutor):
                            self.executor.positions[symbol] = {
                                'qty': pos.get('qty') if pos.get('side') == 'long' else -pos.get('qty'),
                                'avg_price': pos.get('entry_price', 0),
                                'order_id': pos.get('order_id', 'PAPER-1'),
                                'stop_loss': pos.get('sl_price'),
                                'take_profit': pos.get('tp_price')
                            }
                        self.monitor.logger.info(f"  - Restored: {pos['side']} {pos['qty']} {symbol} @ {pos['entry_price']}")
            
            # Restore daily PnL if it's from the same day
            if 'timestamp' in state and 'account' in state:
                last_saved_time = datetime.fromisoformat(state['timestamp'])
                if last_saved_time.date() == datetime.now().date():
                    self.daily_pnl = state['account'].get('daily_pnl', 0.0)
                    self.monitor.logger.info(f"Restored daily PnL of {self.daily_pnl:.2f} from today.")

        except Exception as e:
            self.monitor.logger.error(f"Error loading state: {e}")

    def reconcile_state(self):
        """Reconcile bot's state with the broker's actual positions."""
        self.monitor.logger.info("Reconciling state with broker...")
        try:
            live_positions = self.executor.get_open_positions()
            
            if not live_positions:
                self.monitor.logger.info("No open positions found at broker.")
                # If local state has positions, they might be closed/stale. Clear them.
                if any(self.positions.values()):
                    self.monitor.logger.warning("Local state had positions not found at broker. Clearing local state.")
                    self.positions = {symbol: None for symbol in self.symbols}
                    self.entry_prices = {symbol: None for symbol in self.symbols}
                return

            # Create a set of symbols that have live positions
            live_symbols = {pos['symbol'] for pos in live_positions}

            # Sync live positions with bot's state
            for pos in live_positions:
                symbol = pos['symbol']
                if symbol in self.symbols:
                    self.positions[symbol] = {
                        'qty': pos['qty'],
                        'side': pos['side'],
                        'order_id': pos.get('order_id'),
                        'sl_price': pos.get('sl_price'),
                        'tp_price': pos.get('tp_price'),
                        'entry_price': pos['entry_price'],
                        'entry_time': time.time()
                    }
                    self.entry_prices[symbol] = pos['entry_price']
                    self.monitor.logger.info(f"  - Synced from broker: {pos['side']} {pos['qty']} {symbol} @ {pos['entry_price']} (SL: {pos.get('sl_price')}, TP: {pos.get('tp_price')})")

            # Clear any local positions that are no longer open on the broker
            for symbol in self.symbols:
                if symbol not in live_symbols and self.positions.get(symbol) is not None:
                    self.monitor.logger.warning(f"  - Clearing stale local position for {symbol}.")
                    self.positions[symbol] = None
                    self.entry_prices[symbol] = None
                    
        except Exception as e:
            self.monitor.logger.error(f"Failed to reconcile state with broker: {e}")

    def _load_model(self, model_type: str, symbol: str):
        model_config = self.config.get('model', {})
        
        if model_type == 'xgboost':
            xg_params = model_config.get('xgboost', {})
            # Dynamic path: models/{symbol}_xgboost.json
            actual_path = f"models/{symbol}_xgboost.json"
            
            # Exclude model_path from xg_params
            training_params = {k: v for k, v in xg_params.items() if k != 'model_path'}
            
            model = ForexModel(model_path=actual_path, **training_params)
            if os.path.exists(actual_path):
                model.load_model()
                self.monitor.logger.info(f"[{symbol}] XGBoost Model loaded from {actual_path}")
                return model
            else:
                self.monitor.logger.warning(f"[{symbol}] XGBoost model not found at {actual_path}. Triggering initial training.")
                self._trigger_initial_training(symbol)
                return None

        elif model_type == 'lstm':
            lstm_params = model_config.get('lstm', {})
            # Dynamic path: models/{symbol}_lstm.pth
            model_path = f"models/{symbol}_lstm.pth"
            
            if os.path.exists(model_path):
                import torch
                try:
                    checkpoint = torch.load(model_path, map_location='cpu')
                    state_dict = checkpoint.get('model_state_dict', checkpoint)
                    input_size = state_dict['lstm.weight_ih_l0'].shape[1]
                    hidden_size = state_dict['lstm.weight_ih_l0'].shape[0] // 4
                    model = TradingLSTM(input_size=input_size, hidden_size=hidden_size, num_layers=lstm_params.get('num_layers', 2))
                    if 'model_state_dict' in checkpoint:
                        model.load_state_dict(state_dict)
                    else:
                        model.load_state_dict(state_dict)
                    model.eval()
                    self.monitor.logger.info(f"[{symbol}] LSTM Model loaded from {model_path}")
                    return model
                except Exception as e:
                    self.monitor.logger.error(f"[{symbol}] Failed to load LSTM weights: {e}")
                    self._trigger_initial_training(symbol)
                    return None
            else:
                self.monitor.logger.warning(f"[{symbol}] LSTM model not found at {model_path}. Triggering initial training.")
                self._trigger_initial_training(symbol)
                return None

        elif model_type == 'transformer':
            model_path = f"models/{symbol}_transformer.pth"
            if os.path.exists(model_path):
                import torch
                from models.transformer_model import TradingTransformer
                try:
                    checkpoint = torch.load(model_path, map_location='cpu')
                    state_dict = checkpoint.get('model_state_dict', checkpoint)
                    input_size = checkpoint.get('input_size', 7) # Default to 7
                    model = TradingTransformer(input_size=input_size, d_model=64, nhead=4, num_layers=2, output_size=1)
                    model.load_state_dict(state_dict)
                    model.eval()
                    self.monitor.logger.info(f"[{symbol}] Transformer Model loaded from {model_path}")
                    return model
                except Exception as e:
                    self.monitor.logger.error(f"[{symbol}] Failed to load Transformer weights: {e}")
                    self._trigger_initial_training(symbol)
                    return None
            else:
                self.monitor.logger.warning(f"[{symbol}] Transformer model not found at {model_path}. Triggering initial training.")
                self._trigger_initial_training(symbol)
                return None

    def _trigger_initial_training(self, symbol: str):
        """Adds a symbol to the initial training queue and starts the worker thread if not running."""
        if self.retrainer.is_training.get(symbol, False) or symbol in self.initial_training_queue:
            return # Already training or queued
            
        self.retrainer.is_training[symbol] = True
        self.initial_training_queue.append(symbol)
        
        if not self.initial_training_thread_running:
            self.initial_training_thread_running = True
            import threading
            t = threading.Thread(target=self._process_initial_training_queue)
            t.daemon = True
            t.start()
            
    def _process_initial_training_queue(self):
        """Processes the training queue sequentially to avoid freezing the system."""
        import subprocess, sys
        while self.initial_training_queue:
            symbol = self.initial_training_queue.pop(0)
            self.monitor.logger.info(f"[{symbol}] Starting SEQUENTIAL initial training...")
            try:
                self.monitor.logger.info(f"[{symbol}] Fetching data (running in background)...")
                fetch_result = subprocess.run([sys.executable, "fetch_massive_data.py", "--symbol", symbol], capture_output=True, text=True)
                if fetch_result.returncode != 0:
                    raise RuntimeError(f"Data fetch failed: {fetch_result.stderr[-500:]}")
                
                self.monitor.logger.info(f"[{symbol}] Training XGBoost (running in background)...")
                xgb_result = subprocess.run([sys.executable, "train_model.py", "--symbol", symbol], capture_output=True, text=True)
                if xgb_result.returncode != 0:
                    raise RuntimeError(f"XGBoost training failed: {xgb_result.stderr[-500:]}")
                
                self.monitor.logger.info(f"[{symbol}] Training LSTM (running in background)...")
                lstm_result = subprocess.run([sys.executable, "train.py", "--ticker", symbol, "--model", "lstm", "--epochs", "10"], capture_output=True, text=True)
                if lstm_result.returncode != 0:
                    raise RuntimeError(f"LSTM training failed: {lstm_result.stderr[-500:]}")
                
                self.monitor.logger.info(f"[{symbol}] Training Transformer (running in background)...")
                trans_result = subprocess.run([sys.executable, "train.py", "--ticker", symbol, "--model", "transformer", "--epochs", "10"], capture_output=True, text=True)
                if trans_result.returncode != 0:
                    raise RuntimeError(f"Transformer training failed: {trans_result.stderr[-500:]}")

                expected_files = [f"models/{symbol}_xgboost.json", f"models/{symbol}_lstm.pth", f"models/{symbol}_transformer.pth"]
                missing_files = [path for path in expected_files if not os.path.exists(path)]
                if missing_files:
                    raise RuntimeError(f"Training completed without expected model files: {missing_files}")
                
                self.monitor.logger.info(f"[{symbol}] Initial training complete! Queued for reload.")
                self.retrainer.reload_needed.add(symbol)
            except Exception as e:
                self.monitor.logger.error(f"[{symbol}] Initial training failed: {e}")
            finally:
                self.retrainer.is_training[symbol] = False
                
        self.initial_training_thread_running = False
    def prepare_features(self, df: pd.DataFrame, model_type: str, symbol: str):
        preprocessor = self.preprocessors.get(model_type)
        if not preprocessor:
            return None

        is_synth = (self.market_type == 'synthetics' or "BOOM" in symbol.upper() or "STEP" in symbol.upper() or "CRASH" in symbol.upper())
        try:
            if model_type == 'xgboost':
                df_features = preprocessor.generate_features(df, is_synthetic=is_synth)
                # Ensure stationary ratio scaling matches training for non-synthetics
                if not is_synth and 'Close' in df_features.columns:
                    for ratio_col in ['FVG_Bull', 'FVG_Bear', 'AO', 'MACD', 'MACD_Signal', 'MACD_Diff', 'EMA_Cross']:
                        if ratio_col in df_features.columns:
                            df_features[ratio_col] = df_features[ratio_col] / df_features['Close']
                
                # Directly query the loaded XGBoost booster for its exact expected feature names
                xgb_model = self.models.get(symbol, {}).get('xgboost')
                if xgb_model is not None and hasattr(xgb_model, 'model') and hasattr(xgb_model.model, 'get_booster'):
                    try:
                        expected_cols = xgb_model.model.get_booster().feature_names
                        if expected_cols:
                            for col in expected_cols:
                                if col not in df_features.columns:
                                    df_features[col] = 0.0
                            return df_features[expected_cols] if not df_features.empty else None
                    except Exception:
                        pass

                ignore_cols = ['Target', 'Future_Return', 'Date', 'index', 'Open', 'High', 'Low', 'Close', 'Volume']
                feature_cols = [c for c in df_features.columns if c not in ignore_cols]
                return df_features[feature_cols] if not df_features.empty else None
            
            elif model_type in ['lstm', 'transformer']:
                df_features = preprocessor.generate_features(df, is_synthetic=is_synth)
                # Ensure stationary ratio scaling matches training for non-synthetics
                if not is_synth and 'Close' in df_features.columns:
                    for ratio_col in ['FVG_Bull', 'FVG_Bear', 'AO', 'MACD', 'MACD_Signal', 'MACD_Diff', 'EMA_Cross']:
                        if ratio_col in df_features.columns:
                            df_features[ratio_col] = df_features[ratio_col] / df_features['Close']
                
                # Normalize numeric columns (MUST use same scaler as training!)
                feature_columns = [col for col in df_features.columns if df_features[col].dtype in ['float64', 'int64', 'float32', 'int32']]
                feature_columns = [col for col in feature_columns if col not in ['Date', 'Datetime']]
                
                # Load the scaler saved during training for the SPECIFIC symbol
                scaler_path = f"models/{symbol}_scaler.gz"
                
                if os.path.exists(scaler_path):
                    import joblib
                    import warnings
                    scaler = joblib.load(scaler_path)
                    
                    # Ensure exact feature alignment
                    if hasattr(scaler, 'feature_names_in_'):
                        feature_columns = list(scaler.feature_names_in_)
                        for col in feature_columns:
                            if col not in df_features.columns:
                                df_features[col] = 0.0
                    
                    # Transform while keeping column names to avoid StandardScaler warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        df_features[feature_columns] = scaler.transform(df_features[feature_columns])
                    
                    data_scaled = df_features[feature_columns].values
                    self.monitor.logger.debug(f"{model_type.upper()}: Using saved scaler from {scaler_path}")
                else:
                    # Fallback: Create new scaler (but log warning)
                    self.monitor.logger.warning(f"{model_type.upper()} Scaler not found at {scaler_path}. Using fit_transform (predictions may be unreliable!)")
                    from sklearn.preprocessing import StandardScaler
                    scaler = StandardScaler()
                    # Transform dataframe to avoid warnings, then get values
                    df_features[feature_columns] = scaler.fit_transform(df_features[feature_columns])
                    data_scaled = df_features[feature_columns].values
                
                return data_scaled

        except Exception as e:
            self.monitor.logger.error(f"Error preparing features for {model_type}: {e}")
            return None

    def make_prediction(self, features, model, model_type: str) -> float:
        if features is None or len(features) == 0:
            self.monitor.logger.warning(f"{model_type}: No features provided")
            return None

        if not model:
            self.monitor.logger.warning(f"{model_type}: Model not loaded")
            return None
            
        try:
            if model_type == 'xgboost':
                latest_features = features.iloc[[-1]]
                probs = model.predict(latest_features) # returns prob of class 1
                return float(probs[0])
            
            elif model_type in ['lstm', 'transformer']:
                import torch
                if len(features) < self.seq_length:
                    self.monitor.logger.warning(f"{model_type.upper()}: Insufficient data ({len(features)} < {self.seq_length} required)")
                    return None
                    
                sequence = features[-self.seq_length:]
                if hasattr(sequence, 'values'):
                    sequence = sequence.values

                # Auto-align feature dimensions to model expected input size
                expected_size = None
                if hasattr(model, 'lstm') and hasattr(model.lstm, 'input_size'):
                    expected_size = model.lstm.input_size
                elif hasattr(model, 'encoder') and hasattr(model.encoder, 'in_features'):
                    expected_size = model.encoder.in_features
                elif hasattr(model, 'input_size'):
                    expected_size = model.input_size

                if expected_size is not None and hasattr(sequence, 'shape') and len(sequence.shape) >= 2:
                    curr_features = sequence.shape[-1]
                    if curr_features > expected_size:
                        sequence = sequence[:, :expected_size]
                    elif curr_features < expected_size:
                        pad = np.zeros((sequence.shape[0], expected_size - curr_features), dtype=sequence.dtype)
                        sequence = np.hstack([sequence, pad])

                X_tensor = torch.FloatTensor(sequence).unsqueeze(0)
                with torch.no_grad():
                    logits = model(X_tensor)
                    prediction = torch.sigmoid(logits).item()
                return prediction

        except Exception as e:
            self.monitor.logger.critical(f"[FAIL] MODEL FAILURE ({model_type}): {e}")
            import traceback
            self.monitor.logger.error(traceback.format_exc())
            return None
        
        return None

    def save_market_data(self, symbol, new_df):
        """Append new data to local CSV storage for retraining."""
        if new_df is None or new_df.empty:
            return
            
        data_dir = "data/raw"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            
        file_path = f"{data_dir}/{symbol}.csv"
        
        try:
            if os.path.exists(file_path):
                # Load existing
                existing_df = pd.read_csv(file_path, index_col=0, parse_dates=True)
                existing_df.index = pd.to_datetime(existing_df.index, utc=True, errors='coerce')
                normalized_new_df = new_df.copy()
                normalized_new_df.index = pd.to_datetime(normalized_new_df.index, utc=True, errors='coerce')
                existing_df = existing_df[~existing_df.index.isna()]
                normalized_new_df = normalized_new_df[~normalized_new_df.index.isna()]
                # Combine
                combined_df = pd.concat([existing_df, normalized_new_df])
                # Drop duplicates based on index
                combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                combined_df.sort_index(inplace=True)
                combined_df.to_csv(file_path)
            else:
                normalized_new_df = new_df.copy()
                normalized_new_df.index = pd.to_datetime(normalized_new_df.index, utc=True, errors='coerce')
                normalized_new_df = normalized_new_df[~normalized_new_df.index.isna()]
                normalized_new_df.to_csv(file_path)
        except Exception as e:
            self.monitor.logger.error(f"Error updating CSV for {symbol}: {e}")

    def _fetch_iqoption_data_live(self, symbol, time_interval, max_candles):
        """Fetches candles using the existing connected API instance to prevent rate limits."""
        try:
            granularity_map = {"1m": 60, "2m": 120, "5m": 300, "15m": 900}
            interval = granularity_map.get(time_interval, 120)
            import time
            import concurrent.futures
            
            # Wrap the blocking IQ Option API call in a thread with a 10-second timeout
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.executor.api.get_candles, symbol, interval, max_candles, time.time())
                try:
                    candles = future.result(timeout=10)
                except concurrent.futures.TimeoutError:
                    self.monitor.logger.error(f"Timeout while fetching candles for {symbol}")
                    return None
                    
            if not candles:
                return None
            df = pd.DataFrame(candles)
            df['Date'] = pd.to_datetime(df['from'], unit='s')
            df.set_index('Date', inplace=True)
            df.rename(columns={'max': 'High', 'min': 'Low', 'open': 'Open', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
            df.drop(['id', 'from', 'at', 'to'], axis=1, inplace=True, errors='ignore')
            return df
        except Exception as e:
            self.monitor.logger.error(f"Error fetching live data: {e}")
            return None

    def rotate_symbol(self, old_symbol: str):
        """Automatically find a new active pair, download data, train models, and swap."""
        self.monitor.logger.warning(f"Starting AUTO-PAIR ROTATION to replace suspended pair: {old_symbol}")
        self.rejected_pairs.add(old_symbol)
        
        # 1. Manually poll for open pairs to bypass iqoptionapi get_all_open_time thread crash
        try:
            backup_pairs = [
                'EURUSD-OTC', 'GBPUSD-OTC', 'USDCHF-OTC', 'EURGBP-OTC', 
                'USDJPY-OTC', 'AUDUSD-OTC', 'BTCUSD', 'ETHUSD', 'LTCUSD'
            ]
            
            new_symbol = None
            for pair in backup_pairs:
                if pair in self.rejected_pairs:
                    continue
                self.monitor.logger.info(f"Testing backup pair: {pair}...")
                
                # PRE-CHECK: Verify the asset is actually open for trading by IQ Option
                if hasattr(self.executor, 'is_asset_open'):
                    if not self.executor.is_asset_open(pair):
                        self.monitor.logger.warning(f"Pair {pair} is currently CLOSED by the broker. Skipping to avoid wasting training time.")
                        self.rejected_pairs.add(pair)
                        continue

                df = self._fetch_iqoption_data_live(pair, "5m", 5)
                if df is not None and not df.empty:
                    new_symbol = pair
                    break
                    
            if not new_symbol:
                self.monitor.logger.warning("All backup pairs exhausted. Wiping rejected list and retrying...")
                self.rejected_pairs.clear()
                self.rejected_pairs.add(old_symbol) # Keep the currently failing one blocked
                
                for pair in backup_pairs:
                    if pair in self.rejected_pairs:
                        continue
                    self.monitor.logger.info(f"Testing backup pair (Retry): {pair}...")
                    
                    if hasattr(self.executor, 'is_asset_open'):
                        if not self.executor.is_asset_open(pair):
                            self.monitor.logger.warning(f"Pair {pair} is currently CLOSED by the broker. Skipping.")
                            self.rejected_pairs.add(pair)
                            continue

                    df = self._fetch_iqoption_data_live(pair, "5m", 5)
                    if df is not None and not df.empty:
                        new_symbol = pair
                        break
            
            if not new_symbol:
                self.monitor.logger.error("FATAL: Could not find any active backup pairs. Broker API might be completely down.")
                return False
                
            # Prevent duplicate pairs in active trading list
            if new_symbol in self.symbols:
                self.monitor.logger.warning(f"Pair {new_symbol} is already in the active trading list. Just removing {old_symbol}.")
                self.symbols.remove(old_symbol)
                return True
                
            self.monitor.logger.info(f"Selected new pair: {new_symbol}")
            
            # 2. Fetch Data
            self.monitor.logger.info(f"Fetching 50,000 candles for {new_symbol} (This may take a minute...)")
            res = subprocess.run([sys.executable, "fetch_massive_data.py", "--symbol", new_symbol])
            if res.returncode != 0:
                self.monitor.logger.error(f"Failed to fetch data for {new_symbol}.")
                return False
                
            # 3. Train Models
            self.monitor.logger.info(f"Training XGBoost model for {new_symbol} (Output streaming below)...")
            res_xgb = subprocess.run([sys.executable, "train_model.py", "--symbol", new_symbol])
            if res_xgb.returncode != 0:
                self.monitor.logger.error(f"XGBoost training failed for {new_symbol}.")
                return False
                
            self.monitor.logger.info(f"Training LSTM model for {new_symbol} (Output streaming below)...")
            res_lstm = subprocess.run([sys.executable, "train.py", "--ticker", new_symbol, "--model", "lstm"])
            if res_lstm.returncode != 0:
                self.monitor.logger.error(f"LSTM training failed for {new_symbol}.")
                return False

            self.monitor.logger.info(f"Training Transformer model for {new_symbol} (Output streaming below)...")
            res_trans = subprocess.run([sys.executable, "train.py", "--ticker", new_symbol, "--model", "transformer"])
            if res_trans.returncode != 0:
                self.monitor.logger.error(f"Transformer training failed for {new_symbol}.")
                return False
                
            # 4. Update configuration
            # Ensure we don't wipe out the entire list of symbols when rotating
            if self.market_type in self.config['markets']:
                current_symbols = self.config['markets'][self.market_type].get('symbols', [])
                if old_symbol in current_symbols:
                    current_symbols.remove(old_symbol)
                if new_symbol not in current_symbols:
                    current_symbols.append(new_symbol)
                self.config['markets'][self.market_type]['symbols'] = current_symbols
            
            with open('config.json', 'w') as f:
                json.dump(self.config, f, indent=4)
                
            # 5. Swap out active runtime variables
            if old_symbol in self.symbols:
                self.symbols.remove(old_symbol)
            self.symbols.append(new_symbol)
            
            if old_symbol in self.positions:
                del self.positions[old_symbol]
            self.positions[new_symbol] = None
            
            # Load new models
            self.models[new_symbol] = {
                'xgboost': self._load_model('xgboost', new_symbol),
                'lstm': self._load_model('lstm', new_symbol),
                'transformer': self._load_model('transformer', new_symbol)
            }
            
            self.monitor.logger.info(f"SUCCESS: Auto-Pair Rotation complete. Now trading {new_symbol}!")
            
            # CRITICAL FIX: Training took a long time, the IQ Option websocket is likely dead (WinError 10054).
            # Force a complete reconnection before returning to the trading cycle.
            if self.market_type == 'iqoption' and hasattr(self.executor, 'api'):
                self.monitor.logger.info("Forcing full API reconnection after long training period...")
                try:
                    import threading
                    t = threading.Thread(target=self.executor.api.connect)
                    t.start()
                    t.join(timeout=10)
                    if t.is_alive():
                        self.monitor.logger.error("API Reconnection timed out! (Possible websocket deadlock)")
                except Exception as e:
                    self.monitor.logger.error(f"Failed to reconnect API: {e}")
                    
            return True
            
        except Exception as e:
            self.monitor.logger.error(f"Auto-Pair Rotation failed: {e}")
            return False

    def run_trading_cycle(self):
        self.monitor.logger.info(f"Trading Cycle - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Check for new day to reset daily PnL and trading halt
        current_day = datetime.now().date()
        if current_day != self.last_trade_day:
            self.monitor.logger.info(f"New trading day. Resetting daily PnL from {self.daily_pnl:.2f}.")
            self.daily_pnl = 0.0
            self.last_trade_day = current_day
            self.trading_halted = False

        if self.trading_halted:
            self.monitor.logger.info(
                f"Daily trading halt is active. PnL: ${self.daily_pnl:+.2f}. "
                "Waiting for the next trading day."
            )
            return

        # Daily High-Impact Forex News Briefing (sent once per UTC day to phone via ntfy)
        if hasattr(self, 'news_filter') and self.news_filter.enabled:
            if bool(self.config.get('news_filter', {}).get('daily_briefing_ntfy', True)):
                try:
                    fx_syms = [s for s in self.symbols if s.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS]
                    briefing = self.news_filter.get_today_briefing(symbols=fx_syms, once_per_day=True)
                    if briefing:
                        self.monitor.logger.info(f"[NEWS SHIELD] {briefing.replace(chr(10), ' | ')}")
                        self.monitor.alerts.send_alert(
                            subject="TODAY'S HIGH-IMPACT FOREX NEWS",
                            message=briefing,
                            level="INFO",
                            tags="newspaper,shield",
                        )
                except Exception as e:
                    self.monitor.logger.debug(f"[NEWS SHIELD] Briefing error: {e}")

        # Hot Reload Models if Retraining occurred
        if hasattr(self, 'retrainer'):
            symbols_to_reload = list(self.retrainer.reload_needed)
            for symbol in symbols_to_reload:
                try:
                    self.monitor.logger.info(f"[{symbol}] Reloading models following retraining...")
                    if symbol not in self.models:
                        self.models[symbol] = {}
                    
                    # Reload XGBoost
                    self.models[symbol]['xgboost'] = self._load_model('xgboost', symbol)
                    
                    # Reload LSTM
                    self.models[symbol]['lstm'] = self._load_model('lstm', symbol)

                    # Reload Transformer
                    self.models[symbol]['transformer'] = self._load_model('transformer', symbol)
                    
                    self.retrainer.reload_needed.remove(symbol)
                    self.monitor.logger.info(f"[{symbol}] Models reloaded successfully. Using updated AI.")
                except Exception as e:
                    self.monitor.logger.error(f"[{symbol}] Failed to reload models: {e}")

        # Fetch and log current balance
        try:
            account_info = self.executor.get_account()
            if 'cash' in account_info and account_info['cash'] is not None:
                self.monitor.logger.info(f"[BALANCE] Current Account Balance: ${account_info['cash']:.2f} (Daily PnL: {self.daily_pnl:+.2f})")
                

                # Check Daily Profit Target
                daily_target = self.config.get('risk', {}).get('daily_profit_target', 20.0)
                # Ensure we only prompt once per session if they say yes
                if not hasattr(self, 'target_acknowledged') and self.daily_pnl >= daily_target:
                    self.monitor.logger.info(f"*** DAILY PROFIT TARGET REACHED! (${self.daily_pnl:.2f} >= ${daily_target:.2f})")
                    print("\n" + "="*60)
                    print(f"*** TARGET REACHED! You hit your daily profit goal of ${daily_target:.2f}!")
                    print(f"$$ Current Daily Profit: ${self.daily_pnl:.2f}")
                    print("="*60)
                    user_choice = input("Do you want to continue trading? (yes/no): ").strip().lower()
                    if user_choice not in ['y', 'yes']:
                        self.monitor.logger.info("User chose to stop trading after hitting target. Exiting.")
                        print("Stopping bot. Great trading today!")
                        import sys
                        sys.exit(0)
                    else:
                        self.target_acknowledged = True
                        self.monitor.logger.info("User chose to continue trading beyond the target!")
                        print("Continuing trading... Good luck!")
        except Exception as e:
            pass

        # 1. Fetch Data
        mt5_enabled = self.config.get('brokers', {}).get('mt5', {}).get('enabled', False)
        deriv_enabled = self.config.get('brokers', {}).get('deriv', {}).get('enabled', False)
        
        
        h1_data_map = {}
        self.m1_data_map = {}
        if mt5_enabled:
            # Use MT5 for fast data fetching (works for Synthetics too)
            # Need to map long names back to short names if existing code expects short names?
            # Actually fetch_data_mt5 takes list of symbols. 
            # Current symbols are ["Volatility 75 Index", ...].
            data_map = fetch_data_mt5(self.symbols, n_candles=500, timeframe="M5")
            
            try:
                self.m1_data_map = fetch_data_mt5(self.symbols, n_candles=100, timeframe="M1")
            except Exception as e:
                self.monitor.logger.error(f"Failed to fetch M1 data for Spike Sniper: {e}")
            
            # Phase 2: Fetch H1, M30 & M15 Data (300 bars for full EMA200 warmup on Verified Forex Portfolio)
            try:
                h1_data_map = fetch_data_mt5(self.symbols, n_candles=300, timeframe="H1")
                self.h1_data_map = h1_data_map or {}
                if h1_data_map:
                    self.monitor.logger.info(f"Fetched 1H Trend Data for {len(h1_data_map)} symbols.")
            except Exception as e:
                self.monitor.logger.error(f"Failed to fetch H1 data: {e}")

            try:
                self.m30_data_map = fetch_data_mt5(self.symbols, n_candles=300, timeframe="M30") or {}
                if self.m30_data_map:
                    self.monitor.logger.info(f"Fetched M30 Trend Data for {len(self.m30_data_map)} symbols.")
            except Exception as e:
                self.monitor.logger.error(f"Failed to fetch M30 data: {e}")

            try:
                self.m15_data_map = fetch_data_mt5(self.symbols, n_candles=250, timeframe="M15") or {}
                if self.m15_data_map:
                    self.monitor.logger.info(f"Fetched M15 Trend Data for {len(self.m15_data_map)} symbols.")
            except Exception as e:
                self.monitor.logger.error(f"Failed to fetch M15 data: {e}")
                
        elif self.market_type == 'iqoption':
            from data_loader import fetch_iqoption_data
            import asyncio
            data_map = {}
            for symbol in self.symbols:
                if self.market_type == 'iqoption':
                    df = self._fetch_iqoption_data_live(symbol, "5m", 500)
                else:
                    df = asyncio.run(fetch_iqoption_data(symbol, time_interval="5m", max_candles=500)) # Fallback if needed
                    
                if df is not None:
                    self.save_market_data(symbol, df)
                    data_map[symbol] = df
                    
                    # Phase 2: Fetch 15m Data for Macro Trend Filter
                    if self.market_type == 'iqoption':
                        try:
                            df_h1 = self._fetch_iqoption_data_live(symbol, "15m", 50)
                            if df_h1 is not None and not df_h1.empty:
                                h1_data_map[symbol] = df_h1
                        except Exception as e:
                            self.monitor.logger.error(f"Failed to fetch 15m macro data for {symbol}: {e}")
                else:
                    self.monitor.logger.warning(f"Failed to fetch data for {symbol}. Triggering rotation.")
                    if self.market_type == 'iqoption':
                        self.rotate_symbol(symbol)
                    continue
        elif deriv_enabled or self.market_type == 'synthetics':
            # Fallback to Deriv API
            from data_loader import fetch_historical_data as fetch_deriv
            import asyncio
            data_map = {}
            for symbol in self.symbols:
                df = asyncio.run(fetch_deriv(symbol, time_interval="5m", max_candles=500))
                if df is not None:
                    self.save_market_data(symbol, df)
                    data_map[symbol] = df
        else:
            end_date = datetime.now()
            start_date = end_date - pd.Timedelta(days=60) 
            data_map = fetch_historical_data(self.symbols, start_date=start_date.strftime('%Y-%m-%d'), end_date=end_date.strftime('%Y-%m-%d'))
        
        if not data_map:
             self.monitor.logger.warning("No data fetched.")
             return

        save_data(data_map)
        self.current_df_map = data_map

        for symbol, df in data_map.items():
            if df is None or df.empty:
                self.monitor.logger.warning(f"Insufficient data for {symbol}, skipping.")
                continue
                
            if self.retrainer.is_training.get(symbol, False):
                self.monitor.logger.info(f"[{symbol}] Currently retraining in background. Skipping trading cycle to avoid bad trades.")
                continue
                
            current_price = df['Close'].iloc[-1]
            
            if isinstance(self.executor, PaperTradingExecutor):
                self.executor.set_price(symbol, current_price)
            
            strategy_name = self.config.get('model', {}).get('strategy', 'ai')
            
            prediction_input = None
            if strategy_name in ['ensemble', 'any_strong_signal']:
                predictions = {}
                is_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
                is_fx_port_sym = bool(self.config.get('forex_portfolio', {}).get('enabled', False)) and (symbol.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS)
                is_psar_symbol = (symbol == "Step Index") or ("BTC" in symbol.upper() and bool(self.config.get('risk', {}).get('btcusd_use_psar', True)))

                if is_spike_asset or is_fx_port_sym:
                    # Dedicated Rule-Based Strategy: bypass generic ML ensemble models
                    prediction_input = {}
                else:
                    # Ensure models are loaded for this symbol
                    if symbol not in self.models or not self.models[symbol]:
                        self.models[symbol] = {
                            'xgboost': self._load_model('xgboost', symbol),
                            'lstm': self._load_model('lstm', symbol),
                            'transformer': self._load_model('transformer', symbol)
                        }
                    
                    symbol_models = self.models.get(symbol, {})
                    if not is_psar_symbol and (symbol_models.get('lstm') is None or symbol_models.get('xgboost') is None or symbol_models.get('transformer') is None):
                        self.monitor.logger.warning(
                            f"[{symbol}] Trading skipped: all 3 models (LSTM, XGBoost, Transformer) must be ready."
                        )
                        continue
                    
                    for model_type, model in symbol_models.items():
                        if model is None:
                            continue
                        features = self.prepare_features(df.copy(), model_type, symbol)
                        # Pass model instance explicitly
                        pred_result = self.make_prediction(features, model, model_type)
                        
                        # Only add valid predictions (skip None)
                        if pred_result is not None:
                            predictions[model_type] = pred_result
                    
                    # Update ensemble weights based on recent model accuracy
                    model_weights = self.retrainer.get_model_weights(symbol)
                    self.strategy.set_weights(model_weights)
                    
                    log_preds = {k: f"{v:.2%}" for k,v in predictions.items()}
                    log_weights = {k: f"{v:.1%}" for k,v in model_weights.items()}
                    self.monitor.logger.info(f"Ensemble Predictions for {symbol}: {log_preds} (Weights: {log_weights})")
                    
                    # Guard against empty predictions
                    if predictions and len(predictions) > 0:
                        prediction_input = predictions
                    elif is_psar_symbol:
                        prediction_input = {}
                    else:
                        self.monitor.logger.warning(f"[{symbol}] No valid model predictions available, skipping.")
                        continue
            
            else: # single 'ai' strategy
                model_type = self.config.get('model', {}).get('type', 'xgboost')
                
                # Fetch model for symbol
                model = self.models.get(symbol, {}).get(model_type)
                features = self.prepare_features(df.copy(), model_type, symbol)
                prediction = self.make_prediction(features, model, model_type)
                
                if prediction is None:
                    self.monitor.logger.warning(f"[{symbol}] Prediction failed (model likely untrained). Skipping cycle.")
                    continue
                    
                self.monitor.logger.info(f"Model Prediction for {symbol}: {prediction:.2%} ({'UP' if prediction > 0.5 else 'DOWN'})")
                # Wrap single prediction in dict for strategy compatibility only if using AnyStrongSignalStrategy
                if strategy_name == 'any_strong_signal':
                    prediction_input = {model_type: prediction}
                else:
                    prediction_input = prediction
            if prediction_input is not None:
                # For ensemble, calculate average probability for dashboard display
                if isinstance(prediction_input, dict):
                    if prediction_input:
                        avg_prob = sum(prediction_input.values()) / len(prediction_input)
                        signal = "UP" if avg_prob > 0.5 else "DOWN"
                    else:
                        avg_prob = 0.5
                        signal = "NEUTRAL"
                    self.last_prediction[symbol] = {
                        "prob": avg_prob,
                        "signal": signal,
                        "timestamp": datetime.now().isoformat(),
                        "ensemble": prediction_input  # Keep individual predictions
                    }
                else:
                    signal = "UP" if (prediction_input is not None and prediction_input > 0.5) else "DOWN"
                    self.last_prediction[symbol] = {
                        "prob": prediction_input or 0.5,
                        "signal": signal,
                        "timestamp": datetime.now().isoformat()
                    }
                # Calculate Macro Trend Context (1H for Synthetics, 15m for IQOption)
                trend_context = None
                h1_src = getattr(self, 'h1_data_map', {}) or h1_data_map
                if symbol in h1_src:
                    h1_df = h1_src[symbol]
                    if h1_df is not None and not h1_df.empty and len(h1_df) > 49:
                         # Simple Trend: Price > SMA 50 ?
                         sma_50 = h1_df['Close'].rolling(window=50).mean().iloc[-1]
                         h1_price = h1_df['Close'].iloc[-1]
                         trend_context = 'UP' if h1_price > sma_50 else 'DOWN'
                         self.monitor.logger.info(f"[{symbol}] Macro Trend Context: {trend_context}")
                    
                self.execute_strategy(symbol, prediction_input, current_price, trend_context=trend_context, df=df)


        # 5. Save state for dashboard
        self.save_state()
        
        # 6. Log Cycle Performance
        # ... (logging logic remains the same)

    def execute_strategy(self, symbol, prediction_input, current_price, trend_context=None, df=None):
        if self.trading_halted:
            return

        position_info = self.positions.get(symbol)
        
        # Check post-loss and post-trade cooldowns for this symbol before entering new positions
        if not position_info:
            cooldown_until = self.post_loss_cooldowns.get(symbol)
            if cooldown_until and datetime.now() < cooldown_until:
                rem_mins = (cooldown_until - datetime.now()).total_seconds() / 60.0
                self.monitor.logger.info(
                    f"[{symbol}] In post-loss cooldown ({rem_mins:.1f} min remaining). "
                    "Pausing new entries to avoid secondary spike clusters."
                )
                return

            # Check Universal Post-Trade Cooldown (Step Index & Synthetics)
            pt_until = self.post_trade_cooldowns.get(symbol)
            if pt_until and datetime.now() < pt_until:
                rem_mins = (pt_until - datetime.now()).total_seconds() / 60.0
                self.monitor.logger.info(
                    f"[{symbol}] In post-trade cooldown ({rem_mins:.1f} min remaining). "
                    "Allowing market structure to form before next entry."
                )
                return

        # Track Time-in-Market (candles)
        if position_info:
            self.position_candle_count[symbol] = self.position_candle_count.get(symbol, 0) + 1
        else:
            self.position_candle_count[symbol] = 0
            
        action = None # Initialize action
        
        # Calculate RSI and Bollinger Bands (H1, M15, M5 and M1)
        current_rsi = 50.0  # neutral default M5
        m1_rsi = 50.0       # neutral default M1
        h1_rsi = None       # None indicates missing macro data (fail-closed)
        m15_rsi = None      # None indicates missing macro data
        h1_bb_lower = None
        h1_bb_upper = None
        h1_ema50 = None
        m1_bb_upper = None
        m1_bb_middle = None
        m1_bb_lower = None
        m1_atr = 2.0
        
        try:
            from ta.momentum import RSIIndicator
            from ta.volatility import BollingerBands, AverageTrueRange
            if df is not None and not df.empty and len(df) > 14:
                current_rsi = float(RSIIndicator(df['Close'], window=14).rsi().iloc[-1])
            df_m1 = getattr(self, 'm1_data_map', {}).get(symbol)
            if df_m1 is not None and len(df_m1) > 20:
                m1_rsi = float(RSIIndicator(df_m1['Close'], window=14).rsi().iloc[-1])
                bb = BollingerBands(df_m1['Close'], window=20, window_dev=2)
                m1_bb_upper = float(bb.bollinger_hband().iloc[-1])
                m1_bb_middle = float(bb.bollinger_mavg().iloc[-1])
                m1_bb_lower = float(bb.bollinger_lband().iloc[-1])
                m1_atr = float(AverageTrueRange(high=df_m1['High'], low=df_m1['Low'], close=df_m1['Close'], window=14).average_true_range().iloc[-1])
            else:
                m1_atr = 2.0

            df_h1 = getattr(self, 'h1_data_map', {}).get(symbol)
            if df_h1 is not None and len(df_h1) > 14:
                h1_rsi = float(RSIIndicator(df_h1['Close'], window=14).rsi().iloc[-1])
                if len(df_h1) >= 20:
                    bb_h1 = BollingerBands(df_h1['Close'], window=20, window_dev=2)
                    h1_bb_lower = float(bb_h1.bollinger_lband().iloc[-1])
                    h1_bb_upper = float(bb_h1.bollinger_hband().iloc[-1])
                if len(df_h1) >= 50:
                    h1_ema50 = float(df_h1['Close'].ewm(span=50, adjust=False).mean().iloc[-1])

            df_m15 = getattr(self, 'm15_data_map', {}).get(symbol)
            if df_m15 is not None and len(df_m15) > 14:
                m15_rsi = float(RSIIndicator(df_m15['Close'], window=14).rsi().iloc[-1])
        except Exception as e:
            m1_atr = 2.0
            self.monitor.logger.warning(f"[{symbol}] Indicator calculation warning: {e}")
                
        # Determine raw confidence from prediction_input
        raw_confidence = 0.5
        if isinstance(prediction_input, dict) and prediction_input:
            raw_confidence = sum(prediction_input.values()) / len(prediction_input)
        elif isinstance(prediction_input, (float, int)):
            raw_confidence = float(prediction_input)

        # ========== CHECK EXITS FIRST (SL, TP, TRAILING, TIME, RSI) ==========
        if position_info and self.market_type != 'iqoption':
            # 0. Check TIME-IN-MARKET (Minimum Recovery Snipe Exit for BOOM/CRASH)
            # Step Index is exempt from this — it uses Let It Ride (TP/SL only)
            if self.position_candle_count.get(symbol, 0) >= 1 and self.market_type == 'synthetics' and "STEP" not in symbol.upper():
                sym_up_ex = symbol.upper()
                max_hold = int(self.config.get('risk', {}).get(
                    'boom_max_hold_candles' if 'BOOM' in sym_up_ex else 'crash_max_hold_candles',
                    self.config.get('risk', {}).get('max_hold_candles_synthetics', 3)
                ))
                min_recovery = float(self.config.get('risk', {}).get(
                    'boom_min_recovery_points' if 'BOOM' in sym_up_ex else 'crash_min_recovery_points',
                    self.config.get('risk', {}).get('min_recovery_points', 2.2)
                ))
                entry_p = self.entry_prices.get(symbol)
                is_in_profit = False
                recovery_points = 0.0
                
                if entry_p:
                    if position_info['side'] == 'short':
                        recovery_points = entry_p - current_price
                    elif position_info['side'] == 'long':
                        recovery_points = current_price - entry_p
                    
                    if recovery_points >= min_recovery:
                        is_in_profit = True
                
                # Emergency hard exit if held too long regardless of profit
                if self.position_candle_count.get(symbol, 0) >= max_hold:
                    self.monitor.logger.warning(f"[{symbol}] HARD EXIT: Trade open for {max_hold} minutes. Cutting to avoid next spike. Recovery so far: {recovery_points:.1f} pts")
                    action = TradeAction.CLOSE_POSITION
                elif is_in_profit:
                    self.monitor.logger.info(f"[{symbol}] SNIPE CLOSE: {recovery_points:.1f} pts recovery (target: {min_recovery} pts). Taking profit.")
                    action = TradeAction.CLOSE_POSITION
                else:
                    self.monitor.logger.info(f"[{symbol}] Holding - Recovery: {recovery_points:.1f}/{min_recovery} pts needed. Candle {self.position_candle_count[symbol]}/{max_hold}.")
                
            # 0.5 Check INDICATOR DANGER ZONE (RSI & Bollinger Panic Alert)
            if action is None and self.market_type == 'synthetics':
                pass
                # --- TEMPORARILY DISABLED FOR TESTING ---
                # sym_up = symbol.upper()
                # if "BOOM" in sym_up and position_info['side'] == 'short':
                #     if m1_rsi < 30.0:
                #         self.monitor.logger.warning(f"[{symbol}] !! RSI PANIC ALERT !! M1 RSI dropped to {m1_rsi:.1f} (Danger < 30)! Spike is imminent. Forcing CLOSE.")
                #         action = TradeAction.CLOSE_POSITION
                #     elif m1_bb_lower is not None and current_price <= m1_bb_lower:
                #         self.monitor.logger.warning(f"[{symbol}] !! BOLLINGER PANIC !! Price ({current_price}) pierced Lower Band ({m1_bb_lower:.1f}). Rubber band snapped! Forcing CLOSE.")
                #         action = TradeAction.CLOSE_POSITION
                # elif "CRASH" in sym_up and position_info['side'] == 'long':
                #     if m1_rsi > 70.0:
                #         self.monitor.logger.warning(f"[{symbol}] !! RSI PANIC ALERT !! M1 RSI rose to {m1_rsi:.1f} (Danger > 70)! Spike is imminent. Forcing CLOSE.")
                #         action = TradeAction.CLOSE_POSITION
                #     elif m1_bb_upper is not None and current_price >= m1_bb_upper:
                #         self.monitor.logger.warning(f"[{symbol}] !! BOLLINGER PANIC !! Price ({current_price}) pierced Upper Band ({m1_bb_upper:.1f}). Rubber band snapped! Forcing CLOSE.")
                #         action = TradeAction.CLOSE_POSITION
                # ----------------------------------------
                
            # 1. Check HARD Stop-Loss and Take-Profit
            if action is None:
                sl_price = position_info.get('sl_price')
                tp_price = position_info.get('tp_price')

                if position_info['side'] == 'long':
                    if sl_price and current_price <= sl_price:
                        self.monitor.logger.warning(f"[{symbol}] STOP-LOSS HIT @ {current_price:.4f} (SL: {sl_price:.4f})")
                        action = TradeAction.CLOSE_POSITION
                    elif tp_price and current_price >= tp_price:
                        self.monitor.logger.info(f"[{symbol}] TAKE-PROFIT HIT @ {current_price:.4f} (TP: {tp_price:.4f})")
                        action = TradeAction.CLOSE_POSITION
                elif position_info['side'] == 'short':
                    if sl_price and current_price >= sl_price:
                        self.monitor.logger.warning(f"[{symbol}] STOP-LOSS HIT @ {current_price:.4f} (SL: {sl_price:.4f})")
                        action = TradeAction.CLOSE_POSITION
                    elif tp_price and current_price <= tp_price:
                        self.monitor.logger.info(f"[{symbol}] TAKE-PROFIT HIT @ {current_price:.4f} (TP: {tp_price:.4f})")
                        action = TradeAction.CLOSE_POSITION
            
            # 2. Check TRAILING STOP (only if no hard SL/TP was hit)
            if action is None and self.market_type != 'synthetics':
                trailing_result = self.risk_manager.update_trailing_stop(symbol, current_price)
                if trailing_result['triggered']:
                    self.monitor.logger.warning(f"[{symbol}] TRAILING STOP TRIGGERED - Forcing position close")
                    action = TradeAction.CLOSE_POSITION
        
        # ========== BOOM 900 & CRASH 900 BB-COOLDOWN ENGINE (ISOLATED DEMO ENGINE) ==========
        is_bc900_symbol = (
            bool(self.config.get('boom_crash_900', {}).get('enabled', False))
            and symbol.upper() in BoomCrash900CooldownStrategy.SUPPORTED_SYMBOLS
        )
        if action is None and not position_info and is_bc900_symbol:
            df_m1_bc = getattr(self, 'm1_data_map', {}).get(symbol)
            live_bc_spread = 0.0
            live_bc_price = current_price
            use_mt5_bc = bool(self.config.get('brokers', {}).get('mt5', {}).get('enabled', False)) and not isinstance(self.executor, PaperTradingExecutor)
            if use_mt5_bc:
                try:
                    import MetaTrader5 as mt5
                    mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                    tk = mt5.symbol_info_tick(mapped_sym)
                    if tk and tk.ask > 0 and tk.bid > 0:
                        live_bc_spread = float(tk.ask - tk.bid)
                        live_bc_price = float(tk.bid if "BOOM" in symbol.upper() else tk.ask)
                except Exception:
                    pass

            bc_sig = self.bc900_strategy.analyze(
                symbol=symbol,
                df_m1=df_m1_bc,
                current_price=live_bc_price,
                spread=live_bc_spread,
                df_m5=df,
            )
            if bc_sig.signal_type == BC900SignalType.BUY:
                self.bc900_active_signals[symbol] = bc_sig
                action = TradeAction.GO_LONG
                self.monitor.logger.info(
                    f"[{symbol}] *** BC900 COOLDOWN BUY [{bc_sig.wait_type}]: {bc_sig.reason} | "
                    f"Entry={bc_sig.entry_price} SL={bc_sig.stop_loss} TP={bc_sig.take_profit}"
                )
            elif bc_sig.signal_type == BC900SignalType.SELL:
                self.bc900_active_signals[symbol] = bc_sig
                action = TradeAction.GO_SHORT
                self.monitor.logger.info(
                    f"[{symbol}] *** BC900 COOLDOWN SELL [{bc_sig.wait_type}]: {bc_sig.reason} | "
                    f"Entry={bc_sig.entry_price} SL={bc_sig.stop_loss} TP={bc_sig.take_profit}"
                )
            else:
                self.monitor.logger.info(f"[{symbol}] [BC900 Cooldown] {bc_sig.reason}")
                action = TradeAction.DO_NOTHING

        # ========== SPIKE SNIPER & ANTI-CLUSTER SHIELD (BOOM & CRASH 1000) ==========
        is_synthetic_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
        if action is None and not position_info and is_synthetic_spike_asset and not is_bc900_symbol:
            sym_up = symbol.upper()
            df_m1 = getattr(self, 'm1_data_map', {}).get(symbol)
            df_h1 = getattr(self, 'h1_data_map', {}).get(symbol)

            sig = self.boom_crash_strategy.analyze(
                symbol=symbol,
                df_m1=df_m1,
                df_m5=df,
                df_h1=df_h1,
                df_m15=getattr(self, 'm15_data_map', {}).get(symbol),
                current_price=current_price
            )

            if sig.signal_type == AntiSpikeSignalType.ENTER_SELL:
                recovery_prob = 0.60
                if self.spike_classifier is not None and df_m1 is not None and len(df_m1) >= 30:
                    try:
                        recovery_prob = self.spike_classifier.predict_recovery(df_m1)
                    except Exception as e:
                        self.monitor.logger.warning(f"[{symbol}] ML Classifier evaluation note: {e}")

                gate_threshold = float(self.config.get('risk', {}).get('spike_ml_confidence_threshold', 0.52))
                if recovery_prob >= gate_threshold:
                    self.monitor.logger.info(
                        f"[{symbol}] *** COLD-RUNWAY DRIFT TRIGGERED: {sig.reason} | ML Prob={recovery_prob*100:.1f}%"
                    )
                    self.last_spike_peak[symbol] = sig.spike_extreme
                    action = TradeAction.GO_SHORT
                else:
                    self.monitor.logger.info(
                        f"[{symbol}] Anti-Spike setup valid, but ML gate rejected: {recovery_prob*100:.1f}% vs {gate_threshold*100:.0f}%. WAITING."
                    )
                    action = TradeAction.DO_NOTHING

            elif sig.signal_type == AntiSpikeSignalType.ENTER_BUY:
                self.monitor.logger.info(
                    f"[{symbol}] *** COLD-RUNWAY DRIFT TRIGGERED: {sig.reason}"
                )
                self.last_spike_peak[symbol] = sig.spike_extreme
                action = TradeAction.GO_LONG

            else:
                self.monitor.logger.info(f"[{symbol}] [Cold-Runway Monitor] {sig.reason}")
                action = TradeAction.DO_NOTHING

        # ========== INSTITUTIONAL STRATEGY SUITE (SMC + BREAK/RETEST + ORDER BLOCKS) ==========
        is_gold_symbol = symbol.upper() in ["XAUUSD", "GOLD", "XAUUSDMICRO"]
        if action is None and not position_info and is_gold_symbol:
            suite_decision = self.institutional_suite.evaluate_live(df, symbol=symbol)
            if suite_decision:
                if suite_decision.action == SuiteAction.GO_LONG:
                    action = TradeAction.GO_LONG
                    self.xauusd_active_signals[symbol] = suite_decision
                    self.monitor.logger.info(
                        f"[{symbol}] *** {suite_decision.confidence_tier} LONG: {suite_decision.reason} | "
                        f"Entry: ${suite_decision.entry_price:.2f} | SL: ${suite_decision.stop_loss:.2f} | "
                        f"TP: ${suite_decision.take_profit:.2f} (R:R 1:{suite_decision.risk_reward})"
                    )
                elif suite_decision.action == SuiteAction.GO_SHORT:
                    action = TradeAction.GO_SHORT
                    self.xauusd_active_signals[symbol] = suite_decision
                    self.monitor.logger.info(
                        f"[{symbol}] *** {suite_decision.confidence_tier} SHORT: {suite_decision.reason} | "
                        f"Entry: ${suite_decision.entry_price:.2f} | SL: ${suite_decision.stop_loss:.2f} | "
                        f"TP: ${suite_decision.take_profit:.2f} (R:R 1:{suite_decision.risk_reward})"
                    )
            else:
                action = TradeAction.DO_NOTHING

        # ========== 7-PAIR / 12-ENGINE WALK-FORWARD VERIFIED FOREX PORTFOLIO ==========
        is_forex_portfolio_symbol = (
            bool(self.config.get('forex_portfolio', {}).get('enabled', False))
            and symbol.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS
        )
        if is_forex_portfolio_symbol and position_info is not None:
            # Mark closed bars seen while position is open so closing mid-hour never re-enters on a stale bar
            self.forex_portfolio.mark_bars_evaluated(
                symbol=symbol,
                df_h1=getattr(self, 'h1_data_map', {}).get(symbol),
                df_m30=getattr(self, 'm30_data_map', {}).get(symbol),
                df_m15=getattr(self, 'm15_data_map', {}).get(symbol),
            )
        if action is None and not position_info and is_forex_portfolio_symbol:
            # 1) Isolated FXBot Daily Loss Shield (Option B: never halts Crash 900)
            fx_halted, fx_halt_reason = self.forex_portfolio.check_daily_halt()
            if fx_halted:
                self.monitor.logger.warning(f"[{symbol}] {fx_halt_reason}")
                if self.forex_portfolio.should_notify_daily_halt():
                    self.monitor.alerts.send_alert(
                        subject="FXBOT DAILY LOSS SHIELD TRIGGERED",
                        message=fx_halt_reason,
                        level="WARNING",
                        tags="shield,warning",
                    )
                action = TradeAction.DO_NOTHING
            # 2) Live High-Impact Economic News Blackout Shield (+/-30m around Red-Folder events)
            elif hasattr(self, 'news_filter') and self.news_filter.enabled:
                news_blocked, news_reason, news_ev = self.news_filter.check_blackout(symbol)
                if news_blocked:
                    self.monitor.logger.warning(f"[{symbol}] {news_reason}")
                    if news_ev and self.news_filter.should_notify_event(news_ev):
                        self.monitor.alerts.send_alert(
                            subject=f"NEWS SHIELD PAUSED {news_ev['country']} PAIRS",
                            message=news_reason,
                            level="WARNING",
                            tags="newspaper,shield",
                        )
                    action = TradeAction.DO_NOTHING

        if action is None and not position_info and is_forex_portfolio_symbol:
            df_h1_fx = getattr(self, 'h1_data_map', {}).get(symbol)
            df_m30_fx = getattr(self, 'm30_data_map', {}).get(symbol)
            df_m15_fx = getattr(self, 'm15_data_map', {}).get(symbol)
            live_fx_spread = 0.0
            live_fx_price = current_price
            use_mt5_fx = bool(self.config.get('brokers', {}).get('mt5', {}).get('enabled', False)) and not isinstance(self.executor, PaperTradingExecutor)
            if use_mt5_fx:
                try:
                    import MetaTrader5 as mt5
                    mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                    tk = mt5.symbol_info_tick(mapped_sym)
                    if tk and tk.ask > 0 and tk.bid > 0:
                        live_fx_spread = float(tk.ask - tk.bid)
                        live_fx_price = float((tk.ask + tk.bid) / 2.0)
                except Exception:
                    pass

            fx_sig = self.forex_portfolio.analyze(
                symbol=symbol,
                df_h1=df_h1_fx,
                df_m15=df_m15_fx,
                current_price=live_fx_price,
                spread=live_fx_spread,
                df_m30=df_m30_fx,
            )
            if fx_sig.signal_type == ForexSignalType.BUY:
                self.forex_active_signals[symbol] = fx_sig
                action = TradeAction.GO_LONG
                self.monitor.logger.info(
                    f"[{symbol}] *** FX PORTFOLIO BUY [{fx_sig.engine_name}]: {fx_sig.reason} | "
                    f"Entry={fx_sig.entry_price} SL={fx_sig.stop_loss} TP={fx_sig.take_profit} (R:R 1:{fx_sig.risk_reward})"
                )
            elif fx_sig.signal_type == ForexSignalType.SELL:
                self.forex_active_signals[symbol] = fx_sig
                action = TradeAction.GO_SHORT
                self.monitor.logger.info(
                    f"[{symbol}] *** FX PORTFOLIO SELL [{fx_sig.engine_name}]: {fx_sig.reason} | "
                    f"Entry={fx_sig.entry_price} SL={fx_sig.stop_loss} TP={fx_sig.take_profit} (R:R 1:{fx_sig.risk_reward})"
                )
            else:
                self.monitor.logger.info(f"[{symbol}] [FX Portfolio] {fx_sig.reason}")
                action = TradeAction.DO_NOTHING

        # ========== DUAL-TIMEFRAME PARABOLIC SAR STRATEGY (1H + 5M CONFLUENCE) ==========
        forex_keywords = ['EUR', 'GBP', 'USD', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
        is_forex_symbol = (not is_gold_symbol) and any(curr in symbol.upper() for curr in forex_keywords)
        is_psar_symbol = (not is_gold_symbol) and (
            (symbol == "Step Index") or 
            ("BTC" in symbol.upper() and bool(self.config.get('risk', {}).get('btcusd_use_psar', True))) or
            (is_forex_symbol and bool(self.config.get('risk', {}).get('forex_use_psar', True)))
        )
        if action is None and not position_info and is_psar_symbol:
            df_m5 = df
            df_h1 = getattr(self, 'h1_data_map', {}).get(symbol)
            if df_h1 is None or len(df_h1) < 10:
                use_mt5_fx = bool(self.config.get('brokers', {}).get('mt5', {}).get('enabled', False)) and not isinstance(self.executor, PaperTradingExecutor)
            if use_mt5_fx:
                    try:
                        import MetaTrader5 as mt5
                        mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                        rates_h1 = mt5.copy_rates_from_pos(mapped_sym, mt5.TIMEFRAME_H1, 0, 50)
                        if rates_h1 is not None and len(rates_h1) >= 10:
                            df_h1 = pd.DataFrame(rates_h1)
                            df_h1.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
                    except Exception as e:
                        self.monitor.logger.warning(f"[{symbol}] Failed to fetch live H1 candles for PSAR: {e}")

            signal = self.step_index_strategy.analyze(
                current_rsi=current_rsi,
                current_price=current_price,
                df=df_m5,
                df_h1=df_h1,
                trend_context=trend_context,
                symbol=symbol
            )
            if signal == "BUY":
                action = TradeAction.GO_LONG
            elif signal == "SELL":
                action = TradeAction.GO_SHORT
            else:
                action = TradeAction.DO_NOTHING

            # Consecutive Loss Breaker Check for Step Index
            if symbol == "Step Index" and action in [TradeAction.GO_LONG, TradeAction.GO_SHORT]:
                dir_check = self.directional_cooldowns.get(symbol, {})
                target_side = 'long' if action == TradeAction.GO_LONG else 'short'
                if dir_check.get('side') == target_side and dir_check.get('until'):
                    if datetime.now() < dir_check['until']:
                        rem_mins = (dir_check['until'] - datetime.now()).total_seconds() / 60.0
                        self.monitor.logger.warning(
                            f"[{symbol}] {target_side.upper()} BLOCKED by Consecutive Loss Breaker "
                            f"({rem_mins:.1f} min remaining on pause). Skipping setup to prevent chop trap."
                        )
                        action = TradeAction.DO_NOTHING

        # ========== TOTAL AI LOCKDOWN FOR SPIKE ASSETS ==========
        # Boom and Crash must NEVER fall through to the generic AI/Ensemble decision!
        if action is None and not position_info and is_synthetic_spike_asset:
            action = TradeAction.DO_NOTHING

        # ========== GET AI-DRIVEN ACTION (if no exit was triggered) ==========
        if action is None:
            # Pass trend_context to strategy
            if hasattr(self.strategy, 'get_decision') and 'trend_context' in self.strategy.get_decision.__code__.co_varnames:
                 action = self.strategy.get_decision(prediction_input, position_info, symbol=symbol, trend_context=trend_context)
            else:
                 action = self.strategy.get_decision(prediction_input, position_info, symbol=symbol)

            # --- CRITICAL FIX: Block AI from prematurely closing open positions ---
            # All exits must go through TP/SL, Breakeven Trailing, or Parabolic SAR Reversal.
            # The AI's exit logic (prediction < 0.5) is near-random 1-minute noise
            # and was prematurely closing trades before they had a chance to ride the wave!
            if position_info is not None and action == TradeAction.CLOSE_POSITION:
                self.monitor.logger.info(f"[{symbol}] AI suggested premature close - bypassed. Position will ride the wave to TP/SL or PSAR Reversal.")
                action = TradeAction.DO_NOTHING

            # PREVENT PREMATURE EXITS ON BINARY OPTIONS
            if self.market_type == 'iqoption' and action == TradeAction.CLOSE_POSITION:
                self.monitor.logger.info(f"[{symbol}] AI suggested panic sell, but bypassing to let 5m binary option expire naturally.")
                action = TradeAction.DO_NOTHING

        # Prevent new trades if daily loss limit is hit (BC900 & FXBot use their own isolated daily shields)
        if action in [TradeAction.GO_LONG, TradeAction.GO_SHORT]:
            is_bc900_entry = symbol.upper() in BoomCrash900CooldownStrategy.SUPPORTED_SYMBOLS
            if (not is_forex_portfolio_symbol) and (not is_bc900_entry) and self.daily_loss_limit > 0 and self.daily_pnl <= -self.daily_loss_limit:
                self.trading_halted = True
                self.monitor.logger.warning(
                    f"DAILY LOSS LIMIT HIT: ${self.daily_pnl:+.2f}. "
                    "Trading paused until the next trading day."
                )
                return

            if self.market_type == 'iqoption' and self.daily_loss_limit > 0:
                remaining_loss_budget = self.daily_loss_limit + self.daily_pnl
                if remaining_loss_budget <= 0:
                    self.trading_halted = True
                    self.monitor.logger.warning(
                        "No daily loss budget remains. Trading paused until the next trading day."
                    )
                    return
                
            # HARD RSI FILTER WITH OVERSOLD RESET LOGIC (Exempt Boom/Crash Spike Sniper)
            is_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
            sym_oversold_lock = getattr(self, 'oversold_lock', {}).get(symbol, False)
            
            if current_rsi < 37.50:
                self.oversold_lock[symbol] = True
                sym_oversold_lock = True
            elif current_rsi >= 37.50:
                self.oversold_lock[symbol] = False
                sym_oversold_lock = False

            if action == TradeAction.GO_LONG and current_rsi > 80 and not is_spike_asset and not is_psar_symbol and not is_forex_portfolio_symbol:
                self.monitor.logger.warning(f"[{symbol}] RSI={current_rsi:.1f}. Overbought. Blocking LONG trade despite signal.")
                return
            if action == TradeAction.GO_SHORT and sym_oversold_lock and not is_spike_asset and not is_psar_symbol and not is_forex_portfolio_symbol:
                self.monitor.logger.warning(f"[{symbol}] RSI={current_rsi:.1f}. Danger Zone (RSI < 37.5). Blocking SHORT trade until RSI >= 37.5.")
                return # RSI SHIELD RE-ENABLED


            # HARD CHECK: Enforce Option B shields (max_open_positions=3 + max_per_currency=2) for Forex Portfolio
            if is_forex_portfolio_symbol:
                open_fx_set = {
                    s.upper() for s, p in self.positions.items()
                    if p is not None and s.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS
                }
                # Cross-check live MT5 positions so local state can never under-count open exposure
                if (hasattr(self.executor, 'login') or getattr(self, 'market_type', '') in ['forex', 'synthetics']) and not isinstance(self.executor, PaperTradingExecutor):
                    try:
                        import MetaTrader5 as mt5
                        all_mt5_pos = mt5.positions_get()
                        if all_mt5_pos:
                            for bp in all_mt5_pos:
                                bs = str(getattr(bp, 'symbol', '')).upper()
                                if bs in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS:
                                    open_fx_set.add(bs)
                    except Exception:
                        pass

                allowed_fx, limit_reason = self.forex_portfolio.check_portfolio_limits(symbol, sorted(open_fx_set))
                if not allowed_fx:
                    self.monitor.logger.warning(
                        f"[{symbol}] {limit_reason}. Skipping new {action.name} signal."
                    )
                    return

            # HARD CHECK: Never enter a new trade if a position is already open for this symbol!
            if position_info is not None:
                self.monitor.logger.warning(f"[{symbol}] Position already exists in local state ({position_info.get('side')} {position_info.get('qty')}). Blocking new {action.name} order to prevent duplicate/hedged exposure.")
                return

            # Direct broker check (MT5) to prevent accidental hedging or state desync
            if (hasattr(self.executor, 'login') or getattr(self, 'market_type', '') in ['forex', 'synthetics']) and not isinstance(self.executor, PaperTradingExecutor):
                try:
                    import MetaTrader5 as mt5
                    mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                    broker_positions = mt5.positions_get(symbol=mapped_sym)
                    if broker_positions and len(broker_positions) > 0:
                        bp = broker_positions[0]
                        self.monitor.logger.warning(
                            f"[{symbol}] Broker already has open position (Ticket #{bp.ticket}, {'BUY' if bp.type == 0 else 'SELL'} {bp.volume} @ {bp.price_open}). "
                            f"Blocking new {action.name} trade to prevent duplicate or hedged positions."
                        )
                        # Re-sync local state so it tracks the active position
                        self.positions[symbol] = {
                            'qty': bp.volume,
                            'side': 'long' if bp.type == 0 else 'short',
                            'order_id': str(bp.ticket),
                            'sl_price': float(bp.sl) if bp.sl > 0 else None,
                            'tp_price': float(bp.tp) if bp.tp > 0 else None,
                            'entry_price': float(bp.price_open),
                            'entry_time': time.time()
                        }
                        self.entry_prices[symbol] = float(bp.price_open)
                        return
                except Exception as e:
                    self.monitor.logger.error(f"Error checking broker positions for {symbol}: {e}")

        # ========== EXECUTE TRADE ACTION ==========
        try:
            if action == TradeAction.GO_LONG:
                self.monitor.logger.info(f"GO LONG Signal for {symbol} at {current_price}")
                
                # Calculate size and exits
                account = self.executor.get_account()
                equity = account.get('total_equity', self.config['bot']['initial_capital'])
                qty = 0
                sl_price, tp_price = None, None # Init

                try:
                    if self.market_type == 'iqoption':
                        binary_config = self.config.get('risk', {}).get('binary_options', {})
                        fixed_stake = binary_config.get('stake_amount', 0)
                        risk_pct = binary_config.get('risk_pct', 0.05)
                        account_cash = account.get('cash', 10.0)
                        
                        if fixed_stake > 0:
                            base_qty = max(1.0, float(fixed_stake))
                        else:
                            base_qty = max(1.0, account_cash * risk_pct) # Minimum $1
                        qty = base_qty * self.martingale_multiplier
                        if self.daily_loss_limit > 0:
                            qty = min(qty, self.daily_loss_limit + self.daily_pnl)
                        sl_price, tp_price = None, None
                    # Use Forex specific ATR calculation
                    elif self.market_type in ['forex', 'synthetics', 'dual'] and hasattr(self.risk_manager, 'calculate_forex_position_size') and df is not None:
                        if 'ATR' in df.columns:
                            atr = df['ATR'].iloc[-1]
                        else:
                            import ta
                            atr = ta.volatility.AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range().iloc[-1]
                            
                        action_confidence = raw_confidence if action == TradeAction.GO_LONG else (1.0 - raw_confidence)
                        
                        if symbol == "Step Index":
                            # FIXED: Use safe fixed lot size.
                            qty = float(self.config.get('risk', {}).get('step_index_lot_size', 0.1))
                            tp_price, sl_price = self.step_index_strategy.get_exit_levels(current_price, "BUY", symbol=symbol)
                        elif "BTC" in symbol.upper():
                            # FIXED: Strict BTC micro-lot size and controlled SL/TP
                            qty = float(self.config.get('risk', {}).get('btcusd_lot_size', 0.01))
                            tp_price, sl_price = self.step_index_strategy.get_exit_levels(current_price, "BUY", symbol=symbol)
                        elif is_gold_symbol:
                            active_sig = self.xauusd_active_signals.get(symbol)
                            if active_sig:
                                sl_price = active_sig.stop_loss
                                tp_price = active_sig.take_profit
                                sl_dist = max(1.0, abs(current_price - sl_price))
                                qty = self.xauusd_strategy.calculate_lot_size(
                                    balance=equity,
                                    risk_pct=0.015,
                                    stop_loss_dist=sl_dist,
                                    contract_size=100.0,
                                    min_lot=0.01,
                                    lot_step=0.01
                                )
                            else:
                                sl_price = round(current_price - 5.0, 2)
                                tp_price = round(current_price + 14.0, 2)
                                qty = 0.01
                        elif is_forex_symbol:
                            active_fx = self.forex_active_signals.get(symbol)
                            if is_forex_portfolio_symbol and active_fx:
                                qty = float(self.forex_portfolio.lot_size)
                                live_ask = current_price
                                live_spr = 0.0
                                try:
                                    import MetaTrader5 as mt5
                                    tk = mt5.symbol_info_tick(self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol)
                                    if tk and tk.ask > 0:
                                        live_ask = float(tk.ask)
                                        live_spr = float(max(0.0, tk.ask - tk.bid))
                                except Exception:
                                    pass
                                digits = 3 if 'JPY' in symbol.upper() else 5
                                sl_price = round(live_ask - active_fx.sl_distance, digits)
                                tp_price = round(live_ask + active_fx.tp_distance, digits)
                                active_fx.be_trigger_price = round(live_ask + active_fx.sl_distance, digits) if active_fx.use_breakeven else None
                                active_fx.be_lock_price = round(live_ask + live_spr + (0.05 * active_fx.sl_distance), digits) if active_fx.use_breakeven else None
                            else:
                                qty = self.risk_manager.calculate_forex_position_size(equity, symbol, atr=atr, confidence=action_confidence)
                                tp_price, sl_price = self.step_index_strategy.get_exit_levels(current_price, "BUY", symbol=symbol)
                        elif is_bc900_symbol:
                            active_bc = self.bc900_active_signals.get(symbol)
                            qty = float(self.bc900_strategy.lot_size)
                            if active_bc:
                                sl_price = active_bc.stop_loss
                                tp_price = active_bc.take_profit
                            else:
                                sl_price = round(current_price - self.bc900_strategy.crash_sl_pts, 3)
                                tp_price = round(current_price + 6.0, 3)
                        elif self.market_type == 'synthetics':
                            qty = float(self.config.get('risk', {}).get('crash_lot_size' if 'CRASH' in symbol.upper() else 'boom_lot_size', 0.2))
                            is_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
                            if is_spike_asset:
                                min_rec = float(self.config.get('risk', {}).get('min_recovery_points', 8.0))
                                boom_sl = float(self.config.get('risk', {}).get('boom_sl_points', 10.0))
                                live_p = current_price
                                try:
                                    import MetaTrader5 as mt5
                                    mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                                    tick = mt5.symbol_info_tick(mapped_sym)
                                    if tick:
                                        live_p = tick.ask
                                except Exception:
                                    pass
                                tp_price = round(live_p + min_rec, 4)
                                sl_price = round(live_p - boom_sl, 4)
                                spike_trough = getattr(self, 'last_spike_peak', {}).get(symbol)
                                if spike_trough and spike_trough < live_p:
                                    tight_sl = round(spike_trough - 2.0, 4)
                                    sl_price = max(sl_price, tight_sl)
                            else:
                                exit_prices = self.risk_manager.get_forex_exit_prices(current_price, symbol, 'long', atr=atr)
                                sl_price = exit_prices['stop_loss']
                                tp_price = exit_prices['take_profit']
                        else:
                            qty = self.risk_manager.calculate_forex_position_size(equity, symbol, atr=atr, confidence=action_confidence)
                            exit_prices = self.risk_manager.get_forex_exit_prices(current_price, symbol, 'long', atr=atr)
                            sl_price = exit_prices['stop_loss']
                            tp_price = exit_prices['take_profit']
                    else: # Non-Forex: Stocks, Crypto, etc.
                        # Calculate exit prices first
                        exit_prices = self.risk_manager.get_stock_exit_prices(current_price, 'long')
                        sl_price = exit_prices['stop_loss']
                        tp_price = exit_prices['take_profit']
                        # Calculate position size based on risk and stop loss
                        action_confidence = raw_confidence if action == TradeAction.GO_LONG else (1.0 - raw_confidence)
                        qty = self.risk_manager.calculate_position_size(equity, current_price, sl_price, 'long', confidence=action_confidence)

                except Exception as e:
                     self.monitor.logger.error(f"Error calculating size/exits: {e}")
                     qty = 0 # Safety check

                if qty > 0:
                    active_fx_meta = self.forex_active_signals.get(symbol) if is_forex_portfolio_symbol else None
                    active_bc_meta = self.bc900_active_signals.get(symbol) if is_bc900_symbol else None
                    submit_kwargs = {"order_type": "market", "stop_loss": sl_price, "take_profit": tp_price}
                    if hasattr(self.executor, 'login'):
                        if active_bc_meta:
                            submit_kwargs["magic"] = 400900
                            submit_kwargs["comment"] = f"BC900_{active_bc_meta.wait_type}"
                        else:
                            submit_kwargs["magic"] = 400100
                            submit_kwargs["comment"] = f"FXBot_{symbol}_{active_fx_meta.timeframe}" if active_fx_meta else f"FXBot_{symbol}"
                    order = self.executor.submit_order(symbol, OrderSide.BUY, qty, **submit_kwargs)
                    if order and order.status == OrderStatus.FILLED:
                        actual_entry = getattr(order, 'filled_price', None) or current_price
                        # Update position state with exit prices
                        self.positions[symbol] = {
                            'qty': qty, 
                            'side': 'long',
                            'sl_price': sl_price,
                            'tp_price': tp_price,
                            'order_id': order.id,
                            'entry_time': time.time(),
                            'entry_price': actual_entry,
                            'use_be': active_fx_meta.use_breakeven if active_fx_meta else (False if active_bc_meta else True),
                            'be_trigger_price': active_fx_meta.be_trigger_price if active_fx_meta else None,
                            'be_lock_price': active_fx_meta.be_lock_price if active_fx_meta else None,
                            'engine_name': active_fx_meta.engine_name if active_fx_meta else (f"BC900_{active_bc_meta.wait_type}" if active_bc_meta else None),
                            'is_bc900': bool(active_bc_meta),
                            'hold_candles': active_bc_meta.hold_candles if active_bc_meta else None,
                            'hold_minutes': active_bc_meta.hold_minutes if active_bc_meta else None,
                        }
                        self.entry_prices[symbol] = actual_entry
                        
                        if self.market_type == 'iqoption':
                            self.pending_binary_orders[order.id] = {'symbol': symbol, 'qty': qty, 'timestamp': time.time()}
                        else:
                            # Register with risk manager for trailing stop
                            self.risk_manager.register_position(symbol, current_price, qty, 'long', stop_loss_price=sl_price)
                        
                        if active_bc_meta:
                            eng_tag = f"BC900 [{active_bc_meta.wait_type} | Hold {active_bc_meta.hold_candles}c]"
                            d_fmt = 3
                        elif active_fx_meta:
                            eng_tag = f"FXBot [{active_fx_meta.engine_name}]"
                            d_fmt = 3 if 'JPY' in symbol.upper() else 5
                        else:
                            eng_tag = "AI_ENTRY"
                            d_fmt = 4
                        trade_notes = f"{eng_tag} | SL: {sl_price:.{d_fmt}f}, TP: {tp_price:.{d_fmt}f}" if (sl_price and tp_price) else eng_tag
                        trade_record = TradeRecord(
                            timestamp=datetime.now().isoformat(),
                            symbol=symbol,
                            side='BUY',
                            quantity=qty,
                            price=actual_entry,
                            order_id=order.id,
                            notes=trade_notes
                        )
                        self.monitor.log_trade(trade_record)
                    elif order and order.status == OrderStatus.REJECTED:
                        if self.market_type == 'iqoption':
                            self.monitor.logger.error(f"Order rejected for {symbol}. Possible suspension. Triggering rotation.")
                            self.rotate_symbol(symbol)
                        else:
                            self.monitor.logger.error(f"[{symbol}] Order rejected by broker. Check MT5 error message above.")

            elif action == TradeAction.GO_SHORT:
                self.monitor.logger.info(f"GO SHORT Signal for {symbol} at {current_price}")
                
                # Calculate size and exits
                account = self.executor.get_account()
                equity = account.get('total_equity', self.config['bot']['initial_capital'])
                qty = 0
                sl_price, tp_price = None, None # Init

                try:
                    if self.market_type == 'iqoption':
                        binary_config = self.config.get('risk', {}).get('binary_options', {})
                        fixed_stake = binary_config.get('stake_amount', 0)
                        risk_pct = binary_config.get('risk_pct', 0.05)
                        account_cash = account.get('cash', 10.0)
                        
                        if fixed_stake > 0:
                            base_qty = max(1.0, float(fixed_stake))
                        else:
                            base_qty = max(1.0, account_cash * risk_pct) # Minimum $1
                        qty = base_qty * self.martingale_multiplier
                        if self.daily_loss_limit > 0:
                            qty = min(qty, self.daily_loss_limit + self.daily_pnl)
                        sl_price, tp_price = None, None
                    # Use Forex specific ATR calculation
                    elif self.market_type in ['forex', 'synthetics', 'dual'] and hasattr(self.risk_manager, 'calculate_forex_position_size') and df is not None:
                        if 'ATR' in df.columns:
                            atr = df['ATR'].iloc[-1]
                        else:
                            import ta
                            atr = ta.volatility.AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range().iloc[-1]
                            
                        action_confidence = (1.0 - raw_confidence) if action == TradeAction.GO_SHORT else raw_confidence
                        
                        if symbol == "Step Index":
                            # FIXED: Use safe fixed lot size.
                            qty = float(self.config.get('risk', {}).get('step_index_lot_size', 0.1))
                            tp_price, sl_price = self.step_index_strategy.get_exit_levels(current_price, "SELL", symbol=symbol)
                        elif "BTC" in symbol.upper():
                            # FIXED: Strict BTC micro-lot size and controlled SL/TP
                            qty = float(self.config.get('risk', {}).get('btcusd_lot_size', 0.01))
                            tp_price, sl_price = self.step_index_strategy.get_exit_levels(current_price, "SELL", symbol=symbol)
                        elif is_gold_symbol:
                            active_sig = self.xauusd_active_signals.get(symbol)
                            if active_sig:
                                sl_price = active_sig.stop_loss
                                tp_price = active_sig.take_profit
                                sl_dist = max(1.0, abs(current_price - sl_price))
                                qty = self.xauusd_strategy.calculate_lot_size(
                                    balance=equity,
                                    risk_pct=0.015,
                                    stop_loss_dist=sl_dist,
                                    contract_size=100.0,
                                    min_lot=0.01,
                                    lot_step=0.01
                                )
                            else:
                                sl_price = round(current_price + 5.0, 2)
                                tp_price = round(current_price - 14.0, 2)
                                qty = 0.01
                        elif is_forex_symbol:
                            active_fx = self.forex_active_signals.get(symbol)
                            if is_forex_portfolio_symbol and active_fx:
                                qty = float(self.forex_portfolio.lot_size)
                                live_bid = current_price
                                live_spr = 0.0
                                try:
                                    import MetaTrader5 as mt5
                                    tk = mt5.symbol_info_tick(self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol)
                                    if tk and tk.bid > 0:
                                        live_bid = float(tk.bid)
                                        live_spr = float(max(0.0, tk.ask - tk.bid))
                                except Exception:
                                    pass
                                digits = 3 if 'JPY' in symbol.upper() else 5
                                sl_price = round(live_bid + active_fx.sl_distance, digits)
                                tp_price = round(live_bid - active_fx.tp_distance, digits)
                                active_fx.be_trigger_price = round(live_bid - active_fx.sl_distance, digits) if active_fx.use_breakeven else None
                                active_fx.be_lock_price = round(live_bid - live_spr - (0.05 * active_fx.sl_distance), digits) if active_fx.use_breakeven else None
                            else:
                                qty = self.risk_manager.calculate_forex_position_size(equity, symbol, atr=atr, confidence=action_confidence)
                                tp_price, sl_price = self.step_index_strategy.get_exit_levels(current_price, "SELL", symbol=symbol)
                        elif is_bc900_symbol:
                            active_bc = self.bc900_active_signals.get(symbol)
                            qty = float(self.bc900_strategy.lot_size)
                            if active_bc:
                                sl_price = active_bc.stop_loss
                                tp_price = active_bc.take_profit
                            else:
                                sl_price = round(current_price + self.bc900_strategy.boom_sl_pts, 3)
                                tp_price = round(current_price - 4.0, 3)
                        elif self.market_type == 'synthetics':
                            qty = float(self.config.get('risk', {}).get('crash_lot_size' if 'CRASH' in symbol.upper() else 'boom_lot_size', 0.2))
                            is_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
                            if is_spike_asset:
                                min_rec = float(self.config.get('risk', {}).get('min_recovery_points', 8.0))
                                boom_sl = float(self.config.get('risk', {}).get('boom_sl_points', 10.0))
                                live_p = current_price
                                try:
                                    import MetaTrader5 as mt5
                                    mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                                    tick = mt5.symbol_info_tick(mapped_sym)
                                    if tick:
                                        live_p = tick.bid # SELL fills at Bid
                                except Exception:
                                    pass
                                tp_price = round(live_p - min_rec, 4)
                                sl_price = round(live_p + boom_sl, 4)
                                spike_peak = getattr(self, 'last_spike_peak', {}).get(symbol)
                                if spike_peak and spike_peak > live_p:
                                    tight_sl = round(spike_peak + 2.0, 4)
                                    sl_price = min(sl_price, tight_sl)
                            else:
                                exit_prices = self.risk_manager.get_forex_exit_prices(current_price, symbol, 'short', atr=atr)
                                sl_price = exit_prices['stop_loss']
                                tp_price = exit_prices['take_profit']
                        else:
                            qty = self.risk_manager.calculate_forex_position_size(equity, symbol, atr=atr, confidence=action_confidence)
                            exit_prices = self.risk_manager.get_forex_exit_prices(current_price, symbol, 'short', atr=atr)
                            sl_price = exit_prices['stop_loss']
                            tp_price = exit_prices['take_profit']
                    else: # Non-Forex: Stocks, Crypto, etc.
                        # Calculate exit prices first
                        exit_prices = self.risk_manager.get_stock_exit_prices(current_price, 'short')
                        sl_price = exit_prices['stop_loss']
                        tp_price = exit_prices['take_profit']
                        # Calculate position size based on risk and stop loss
                        action_confidence = (1.0 - raw_confidence) if action == TradeAction.GO_SHORT else raw_confidence
                        qty = self.risk_manager.calculate_position_size(equity, current_price, sl_price, 'short', confidence=action_confidence)

                except Exception as e:
                     self.monitor.logger.error(f"Error calculating size/exits: {e}")
                     qty = 0

                if qty > 0:
                    active_fx_meta = self.forex_active_signals.get(symbol) if is_forex_portfolio_symbol else None
                    active_bc_meta = self.bc900_active_signals.get(symbol) if is_bc900_symbol else None
                    submit_kwargs = {"order_type": "market", "stop_loss": sl_price, "take_profit": tp_price}
                    if hasattr(self.executor, 'login'):
                        if active_bc_meta:
                            submit_kwargs["magic"] = 400900
                            submit_kwargs["comment"] = f"BC900_{active_bc_meta.wait_type}"
                        else:
                            submit_kwargs["magic"] = 400100
                            submit_kwargs["comment"] = f"FXBot_{symbol}_{active_fx_meta.timeframe}" if active_fx_meta else f"FXBot_{symbol}"
                    order = self.executor.submit_order(symbol, OrderSide.SELL, qty, **submit_kwargs)
                    if order and order.status == OrderStatus.FILLED:
                        actual_entry = getattr(order, 'filled_price', None) or current_price
                        self.positions[symbol] = {
                            'qty': qty, 
                            'side': 'short',
                            'sl_price': sl_price,
                            'tp_price': tp_price,
                            'order_id': order.id,
                            'entry_time': time.time(),
                            'entry_price': actual_entry,
                            'use_be': active_fx_meta.use_breakeven if active_fx_meta else (False if active_bc_meta else True),
                            'be_trigger_price': active_fx_meta.be_trigger_price if active_fx_meta else None,
                            'be_lock_price': active_fx_meta.be_lock_price if active_fx_meta else None,
                            'engine_name': active_fx_meta.engine_name if active_fx_meta else (f"BC900_{active_bc_meta.wait_type}" if active_bc_meta else None),
                            'is_bc900': bool(active_bc_meta),
                            'hold_candles': active_bc_meta.hold_candles if active_bc_meta else None,
                            'hold_minutes': active_bc_meta.hold_minutes if active_bc_meta else None,
                        }
                        self.entry_prices[symbol] = actual_entry
                        
                        if self.market_type == 'iqoption':
                            self.pending_binary_orders[order.id] = {'symbol': symbol, 'qty': qty, 'timestamp': time.time()}
                        else:
                            self.risk_manager.register_position(symbol, current_price, qty, 'short', stop_loss_price=sl_price)
                        
                        if active_bc_meta:
                            eng_tag = f"BC900 [{active_bc_meta.wait_type} | Hold {active_bc_meta.hold_candles}c]"
                            d_fmt = 3
                        elif active_fx_meta:
                            eng_tag = f"FXBot [{active_fx_meta.engine_name}]"
                            d_fmt = 3 if 'JPY' in symbol.upper() else 5
                        else:
                            eng_tag = "AI_ENTRY"
                            d_fmt = 4
                        trade_notes = f"{eng_tag} | SL: {sl_price:.{d_fmt}f}, TP: {tp_price:.{d_fmt}f}" if (sl_price and tp_price) else eng_tag
                        trade_record = TradeRecord(
                            timestamp=datetime.now().isoformat(),
                            symbol=symbol,
                            side='SELL',
                            quantity=qty,
                            price=actual_entry,
                            order_id=order.id,
                            notes=trade_notes
                        )
                        self.monitor.log_trade(trade_record)
                    elif order and order.status == OrderStatus.REJECTED:
                        if self.market_type == 'iqoption':
                            self.monitor.logger.error(f"Order rejected for {symbol}. Possible suspension. Triggering rotation.")
                            self.rotate_symbol(symbol)
                        else:
                            self.monitor.logger.error(f"[{symbol}] Order rejected by broker. Check MT5 error message above.")

            elif action == TradeAction.CLOSE_POSITION:
                if position_info:
                    self.monitor.logger.info(f"Closing Position for {symbol}")
                    
                    if self.market_type == 'iqoption':
                        # Use IQ Option early sell feature
                        order_id = position_info.get('order_id')
                        success = self.executor.close_position(symbol, order_id)
                        
                        if success:
                            # We simulate an order object so the rest of the code works
                            order = Order(id=str(order_id), symbol=symbol, side=OrderSide.SELL, quantity=position_info['qty'], order_type="binary", status=OrderStatus.FILLED, filled_price=current_price)
                            
                            # MUST remove it from pending orders so the background win-checker doesn't crash trying to find an already-sold option
                            if str(order_id) in self.pending_binary_orders:
                                del self.pending_binary_orders[str(order_id)]
                            elif int(order_id) in self.pending_binary_orders:
                                del self.pending_binary_orders[int(order_id)]
                        else:
                            order = None
                    else:
                        # Close position manually by submitting opposite order
                        qty = position_info['qty']
                        close_side = OrderSide.SELL if position_info['side'] == 'long' else OrderSide.BUY
                        
                        # Use kwargs to pass position_id to executor if it supports it
                        order = None
                        is_paper = isinstance(self.executor, PaperTradingExecutor)
                        if hasattr(self.executor, 'close_position') and (self.market_type in ['forex', 'synthetics', 'dual'] or is_paper):
                            if is_paper and hasattr(self.executor, 'set_price'):
                                self.executor.set_price(symbol, current_price)
                            success = self.executor.close_position(symbol, position_info.get('order_id'))
                            if success:
                                order = Order(id=str(position_info.get('order_id')), symbol=symbol, side=close_side, quantity=qty, order_type="market", status=OrderStatus.FILLED, filled_price=current_price)
                            else:
                                broker_name = "Paper Trading" if is_paper else "MT5"
                                self.monitor.logger.error(f"[{symbol}] Failed to close position #{position_info.get('order_id')} on {broker_name}. NOT submitting reverse order (hedging prevention).")
                        elif self.market_type not in ['forex', 'synthetics', 'dual']:
                            order = self.executor.submit_order(symbol, close_side, qty, order_type="market")
                    
                    if order and order.status == OrderStatus.FILLED:
                        # Calculate PnL
                        entry = self.entry_prices.get(symbol, current_price)
                        if position_info['side'] == 'long':
                            bg_pnl = (current_price - entry) * qty
                        else:
                            bg_pnl = (entry - current_price) * qty
                        
                        self.daily_pnl += bg_pnl
                        
                        # Apply post-trade protections (cooldown + consecutive loss breaker)
                        self._handle_post_trade_protections(symbol, position_info.get('side'), bg_pnl)
                        
                        trade_record = TradeRecord(
                            timestamp=datetime.now().isoformat(),
                            symbol=symbol,
                            side='CLOSE',
                            quantity=qty,
                            price=current_price,
                            order_id=order.id,
                            pnl=bg_pnl,
                            notes="PnL: {:.2f}".format(bg_pnl)
                        )
                        self.monitor.log_trade(trade_record)
                        
                        # Record result for adaptive retraining
                        self.retrainer.record_result(symbol, bg_pnl)
                        
                        # Reset state
                        self.positions[symbol] = None
                        self.entry_prices[symbol] = 0

        except Exception as e:
            self.monitor.logger.error(f"Order Execution Failed: {e}")

    def save_state(self):
        try:
            state_dir = 'state'
            if not os.path.exists(state_dir):
                os.makedirs(state_dir)
            
            account = self.executor.get_account()
            
            pos_list = []
            for sym, pos in self.positions.items():
                if pos:
                    entry_p = self.entry_prices.get(sym, 0) or 0
                    current_p = None
                    if self.websocket_client and self.websocket_client.is_connected():
                        current_p = self.websocket_client.get_latest_price(sym)
                    if not current_p and hasattr(self.executor, 'current_prices'):
                        current_p = self.executor.current_prices.get(sym)
                    if not current_p:
                        current_p = entry_p

                    if pos.get('side') == 'long':
                        upl = (current_p - entry_p) * pos['qty'] if (current_p and entry_p) else 0.0
                    else:
                        upl = (entry_p - current_p) * pos['qty'] if (current_p and entry_p) else 0.0

                    pos_list.append({
                        "symbol": sym,
                        "qty": pos['qty'],
                        "side": pos['side'],
                        "order_id": pos.get('order_id', 'PAPER-1'),
                        "sl_price": pos.get('sl_price'),
                        "tp_price": pos.get('tp_price'),
                        "entry_price": entry_p,
                        "unrealized_pl": round(upl, 2)
                    })

            # Read recent logs
            latest_logs = []
            try:
                if os.path.exists('logs/trading.log'):
                    with open('logs/trading.log', 'r') as log_f:
                        latest_logs = log_f.readlines()[-20:]
            except Exception:
                pass
                
            state = {
                "timestamp": datetime.now().isoformat(),
                "market_type": self.market_type,
                "symbols": self.symbols,
                "account": {
                    "cash": account.get('cash', 0),
                    "equity": account.get('total_equity', 0),
                    "return_pct": account.get('return_pct', 0),
                    "buying_power": account.get('buying_power', 0),
                    "daily_pnl": self.daily_pnl
                },
                "positions": pos_list,
                "trade_history": self.monitor.get_recent_trades(50), 
                "predictions": self.last_prediction,
                "latest_logs": latest_logs 
            }
            
            with open(f'{state_dir}/bot_status.json', 'w') as f:
                json.dump(state, f, indent=2)
                
            # Notify the dashboard whenever state changes!
            self._notify_dashboard()
            
        except Exception as e:
            self.monitor.logger.error(f"Error saving state: {e}")

    def _handle_post_trade_protections(self, symbol: str, side: str, pnl: float):
        """
        Anti-Chop and Overtrading Guard:
        1. Universal Post-Trade Cooldown: Pauses new entries on this symbol for X minutes (default 5m)
        2. Consecutive Loss Breaker: If symbol takes 2 consecutive losses on the same side,
           pauses THAT side for 15 minutes.
        """
        now = datetime.now()
        side_norm = side.lower() if side else 'unknown'
        
        # 1. Asymmetric Post-Trade Cooldown (Step Index & Synthetics)
        # Tiered based on market structure:
        # - Big Win (>= $2.50): 10 minutes (allow post-extension consolidation to settle)
        # - Stop Loss (< -$0.50): 10 minutes (allow counter-trend momentum to exhaust)
        # - Scratch/Micro-Move (-$0.50 to $2.50): 5 minutes (price was just testing levels)
        cooldown_win_mins = float(self.config.get('risk', {}).get('step_index_cooldown_win_minutes', 10.0))
        cooldown_loss_mins = float(self.config.get('risk', {}).get('step_index_cooldown_loss_minutes', 10.0))
        cooldown_scratch_mins = float(self.config.get('risk', {}).get('step_index_cooldown_scratch_minutes', 5.0))

        if pnl >= 2.50:
            pt_cooldown_mins = cooldown_win_mins
            cooldown_desc = "Big Win (Post-Run Exhaustion Buffer)"
        elif pnl < -0.50:
            pt_cooldown_mins = cooldown_loss_mins
            cooldown_desc = "Stop-Out (Counter-Momentum Exhaustion Guard)"
        else:
            pt_cooldown_mins = cooldown_scratch_mins
            cooldown_desc = "Scratch/Micro-Move Buffer"

        if "STEP" in symbol.upper() or self.market_type in ['synthetics', 'dual']:
            self.post_trade_cooldowns[symbol] = now + timedelta(minutes=pt_cooldown_mins)
            self.monitor.logger.info(
                f"[{symbol}] Position closed (PnL: ${pnl:.2f}). Activating {pt_cooldown_mins:.0f}-min {cooldown_desc} cooldown."
            )

        # 2. Consecutive Loss Breaker (Anti-Chop Guard)
        if pnl < -0.10: # Significant loss (not a scratch or breakeven)
            loss_info = self.consecutive_losses.get(symbol, {'side': None, 'count': 0})
            if loss_info.get('side') == side_norm:
                loss_info['count'] += 1
            else:
                loss_info['side'] = side_norm
                loss_info['count'] = 1
            self.consecutive_losses[symbol] = loss_info
            
            max_losses = int(self.config.get('risk', {}).get('step_index_max_consecutive_losses', 2))
            loss_cd_mins = float(self.config.get('risk', {}).get('step_index_consecutive_loss_cooldown_minutes', 15.0))
            
            if loss_info['count'] >= max_losses:
                self.directional_cooldowns[symbol] = {
                    'side': side_norm,
                    'until': now + timedelta(minutes=loss_cd_mins)
                }
                self.monitor.logger.warning(
                    f"[{symbol}] CONSECUTIVE LOSS BREAKER TRIGGERED! {loss_info['count']} consecutive {side_norm.upper()} losses. "
                    f"Locking out {side_norm.upper()} trades for {loss_cd_mins:.0f} minutes to avoid chop trap."
                )
            else:
                self.monitor.logger.info(
                    f"[{symbol}] Recorded {loss_info['count']}/{max_losses} consecutive {side_norm.upper()} loss."
                )
        elif pnl >= 0.20:
            # Clean profitable trade: reset consecutive loss streak
            if symbol in self.consecutive_losses:
                self.consecutive_losses[symbol] = {'side': None, 'count': 0}

        # Persist cooldowns so restarts do not clear active protections
        self._save_cooldowns()

    def _save_cooldowns(self):
        try:
            state_dir = 'state'
            os.makedirs(state_dir, exist_ok=True)
            data = {
                "post_trade_cooldowns": {
                    s: dt.isoformat() if dt else None for s, dt in self.post_trade_cooldowns.items()
                },
                "post_loss_cooldowns": {
                    s: dt.isoformat() if dt else None for s, dt in self.post_loss_cooldowns.items()
                },
                "consecutive_losses": self.consecutive_losses,
                "directional_cooldowns": {
                    s: {
                        'side': val.get('side'),
                        'until': val.get('until').isoformat() if val.get('until') else None
                    } for s, val in self.directional_cooldowns.items()
                }
            }
            with open(os.path.join(state_dir, 'cooldowns.json'), 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            self.monitor.logger.error(f"Error saving cooldowns: {e}")

    def _load_cooldowns(self):
        try:
            filepath = os.path.join('state', 'cooldowns.json')
            if not os.path.exists(filepath):
                return
            with open(filepath, 'r') as f:
                data = json.load(f)
            now = datetime.now()
            
            # Post trade cooldowns
            for s, dt_str in data.get('post_trade_cooldowns', {}).items():
                if dt_str and s in self.post_trade_cooldowns:
                    dt = datetime.fromisoformat(dt_str)
                    if dt > now:
                        self.post_trade_cooldowns[s] = dt
            
            # Post loss cooldowns
            for s, dt_str in data.get('post_loss_cooldowns', {}).items():
                if dt_str and s in self.post_loss_cooldowns:
                    dt = datetime.fromisoformat(dt_str)
                    if dt > now:
                        self.post_loss_cooldowns[s] = dt

            # Consecutive losses
            for s, val in data.get('consecutive_losses', {}).items():
                if isinstance(val, dict) and s in self.consecutive_losses:
                    self.consecutive_losses[s] = val

            # Directional cooldowns
            for s, val in data.get('directional_cooldowns', {}).items():
                if isinstance(val, dict) and val.get('until') and s in self.directional_cooldowns:
                    dt = datetime.fromisoformat(val['until'])
                    if dt > now:
                        self.directional_cooldowns[s] = {'side': val.get('side'), 'until': dt}
            
            self.monitor.logger.info("Persisted cooldowns and loss breaker state loaded successfully.")
        except Exception as e:
            self.monitor.logger.error(f"Error loading cooldowns: {e}")

    def check_exits(self):
        """
        Lightweight check running every second.
        Monitors Stop-Loss, Take-Profit, Snipe Recovery, and 5-min timeout in real time.
        Works via WebSocket or direct MT5 tick polling.
        """
        try:
            # Only check if we have active positions
            active_symbols = [s for s, pos in self.positions.items() if pos is not None]
            if not active_symbols:
                return

            use_mt5 = False
            try:
                import MetaTrader5 as mt5
                use_mt5 = hasattr(self.executor, 'login') or getattr(self, 'market_type', '') in ['forex', 'synthetics']
            except ImportError:
                use_mt5 = False

            has_ws = bool(self.websocket_client and self.websocket_client.is_connected())
            if not has_ws and not use_mt5:
                return
            
            for symbol in active_symbols:
                try:
                    position_info = self.positions[symbol]
                    order_id = position_info.get('order_id')
                    position_side = position_info.get('side', 'short')
                    
                    # 1. If using MT5, check if the position was ALREADY closed by MT5's server-side TP or SL
                    if use_mt5 and not isinstance(self.executor, PaperTradingExecutor) and order_id and str(order_id).isdigit():
                        try:
                            ticket = int(order_id)
                            mt5_pos = mt5.positions_get(ticket=ticket)
                            if not mt5_pos or len(mt5_pos) == 0:
                                # Position was closed by MT5 server (Take Profit or Stop Loss executed!)
                                from_t = datetime.now() - timedelta(minutes=20)
                                to_t = datetime.now() + timedelta(minutes=2)
                                deals = mt5.history_deals_get(from_t, to_t)
                                pnl = 0.0
                                close_p = position_info.get('entry_price', 0)
                                if deals:
                                    for d in reversed(deals):
                                        if d.position_id == ticket and d.entry == 1:
                                            pnl = float(d.profit) + float(getattr(d, 'swap', 0.0)) + float(getattr(d, 'commission', 0.0))
                                            close_p = float(d.price)
                                            break
                                self.monitor.logger.info(f"[{symbol}] MT5 Server-side TP/SL filled! Net PnL: ${pnl:.2f}")
                                if symbol.upper() in BoomCrash900CooldownStrategy.SUPPORTED_SYMBOLS:
                                    self.bc900_strategy.record_pnl(pnl)
                                    self.monitor.logger.info(f"[{symbol}] BC900 Isolated Daily PnL: ${self.bc900_strategy.daily_pnl:+.2f}")
                                elif symbol.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS:
                                    self.forex_portfolio.record_pnl(pnl)
                                    self.monitor.logger.info(
                                        f"[{symbol}] FXBot Isolated Daily PnL: ${self.forex_portfolio.daily_pnl:+.2f} "
                                        f"(Daily Loss Limit: -${self.forex_portfolio.daily_loss_limit:.2f})"
                                    )
                                    if self.forex_portfolio.should_notify_daily_halt():
                                        _, halt_msg = self.forex_portfolio.check_daily_halt()
                                        self.monitor.alerts.send_alert(
                                            subject="FXBOT DAILY LOSS SHIELD TRIGGERED",
                                            message=halt_msg,
                                            level="WARNING",
                                            tags="shield,warning",
                                        )
                                else:
                                    if pnl < 0 and ("BOOM" in symbol.upper() or "CRASH" in symbol.upper()):
                                        cd_mins = float(self.config.get('risk', {}).get('post_loss_cooldown_minutes', 10.0))
                                        self.post_loss_cooldowns[symbol] = datetime.now() + timedelta(minutes=cd_mins)
                                        self.monitor.logger.warning(
                                            f"[{symbol}] Loss recorded (${pnl:.2f}). Activating {cd_mins:.0f}-minute post-loss cooldown to avoid double spikes."
                                        )
                                    self.daily_pnl += pnl
                                self._handle_post_trade_protections(symbol, position_side, pnl)
                                trade_record = TradeRecord(
                                    timestamp=datetime.now().isoformat(),
                                    symbol=symbol,
                                    side='CLOSE',
                                    quantity=position_info['qty'],
                                    price=close_p,
                                    order_id=str(ticket),
                                    pnl=pnl,
                                    notes=f"MT5 Server TP/SL Filled: PnL=${pnl:.2f}"
                                )
                                self.monitor.log_trade(trade_record)
                                self.retrainer.record_result(symbol, pnl)
                                self.positions[symbol] = None
                                self.entry_prices[symbol] = 0
                                self.risk_manager.close_position(symbol, close_p)
                                if symbol.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS:
                                    self.forex_portfolio.mark_bars_evaluated(
                                        symbol=symbol,
                                        df_h1=getattr(self, 'h1_data_map', {}).get(symbol),
                                        df_m30=getattr(self, 'm30_data_map', {}).get(symbol),
                                        df_m15=getattr(self, 'm15_data_map', {}).get(symbol),
                                    )
                                continue
                        except Exception as e:
                            self.monitor.logger.error(f"Error checking MT5 position status for {symbol}: {e}")
                    
                    # 2. Get real-time exit price (Ask for short close, Bid for long close)
                    current_price = None
                    if has_ws:
                        current_price = self.websocket_client.get_latest_price(symbol)
                    elif use_mt5:
                        mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                        tick = mt5.symbol_info_tick(mapped_sym)
                        if tick:
                            # To exit a SHORT, we must BUY at Ask. To exit a LONG, we SELL at Bid.
                            current_price = tick.ask if position_info['side'] == 'short' else tick.bid
                    
                    if current_price is None:
                        continue
                    
                    # 3. Check exit conditions
                    sl_price = position_info.get('sl_price')
                    tp_price = position_info.get('tp_price')
                    position_side = position_info['side']
                    entry_p = self.entry_prices.get(symbol) or position_info.get('entry_price', current_price)
                    is_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
                    
                    should_close = False
                    exit_reason = ""
                    
                    is_bc900_pos = symbol.upper() in BoomCrash900CooldownStrategy.SUPPORTED_SYMBOLS
                    if is_bc900_pos:
                        raw_et = position_info.get('entry_time')
                        if isinstance(raw_et, (int, float)):
                            elapsed_secs = time.time() - raw_et
                        elif isinstance(raw_et, str):
                            try:
                                elapsed_secs = (datetime.now() - datetime.fromisoformat(raw_et)).total_seconds()
                            except Exception:
                                elapsed_secs = 0.0
                        else:
                            elapsed_secs = 0.0
                        hold_c = int(position_info.get('hold_candles') or self.bc900_strategy.hold_candles)
                        hold_mins = int(position_info.get('hold_minutes') or (hold_c * self.bc900_strategy.bar_minutes))
                        net_pts = (entry_p - current_price) if position_side == 'short' else (current_price - entry_p)
                        if sl_price and ((position_side == 'short' and current_price >= sl_price) or (position_side == 'long' and current_price <= sl_price)):
                            should_close = True
                            exit_reason = f"BC900 STOP-LOSS HIT @ {current_price:.3f} (Net: {net_pts:+.2f} pts)"
                        elif elapsed_secs >= (hold_mins * 60 - 2):
                            should_close = True
                            exit_reason = f"BC900 TIMED EXIT ({hold_c} {self.bc900_strategy.timeframe} / {int(elapsed_secs)}s): Banking {net_pts:+.2f} net pts"
                    elif is_spike_asset:
                        raw_et = position_info.get('entry_time')
                        if isinstance(raw_et, (int, float)):
                            elapsed_secs = time.time() - raw_et
                        elif isinstance(raw_et, str):
                            try:
                                elapsed_secs = (datetime.now() - datetime.fromisoformat(raw_et)).total_seconds()
                            except Exception:
                                elapsed_secs = 0.0
                        else:
                            elapsed_secs = 0.0
                        held_c = self.position_candle_count.get(symbol, 0)
                        gross_rec = (entry_p - current_price) if position_side == 'short' else (current_price - entry_p)

                        # --- Pillar 5+: 1-Candle Instant Break-Even Shield (95%+ Capital Defense) ---
                        be_trigger = float(self.config.get('risk', {}).get('boom_be_trigger_points', 1.0))
                        be_lock = float(self.config.get('risk', {}).get('boom_be_lock_points', 0.1))
                        is_be_locked = position_info.get('be_set', False)

                        if gross_rec >= be_trigger and not is_be_locked:
                            new_sl = round(entry_p - be_lock, 2) if position_side == 'short' else round(entry_p + be_lock, 2)
                            order_id = position_info.get('order_id')
                            if hasattr(self.executor, 'modify_position') and order_id:
                                try:
                                    self.executor.modify_position(symbol, order_id, new_sl)
                                except Exception as e:
                                    self.monitor.logger.warning(f"[{symbol}] Broker modify SL note: {e}")
                            position_info['sl_price'] = new_sl
                            sl_price = new_sl
                            position_info['be_set'] = True
                            self.monitor.logger.info(
                                f"[{symbol}] *** BREAK-EVEN SHIELD ACTIVATED at +{gross_rec:.2f} pts! "
                                f"SL locked at {new_sl:.2f} (entry: {entry_p:.2f}). Trade is now 100% RISK-FREE ($0.00 loss risk)."
                            )

                        # 1. Evaluate Cold-Runway 2-Candle exit, profit target, or SL hit
                        should_strat_exit, strat_reason = self.boom_crash_strategy.should_exit(
                            symbol=symbol,
                            position_side=position_side,
                            entry_price=entry_p,
                            current_price=current_price,
                            stop_loss=sl_price,
                            take_profit=tp_price,
                            held_candles=held_c,
                            elapsed_secs=elapsed_secs,
                            is_be_locked=position_info.get('be_set', False)
                        )
                        if should_strat_exit:
                            should_close = True
                            exit_reason = strat_reason
                        sym_up_chk = symbol.upper()
                        min_rec = float(self.config.get('risk', {}).get(
                            'boom_min_recovery_points' if 'BOOM' in sym_up_chk else 'crash_min_recovery_points',
                            self.config.get('risk', {}).get('min_recovery_points', 2.2)
                        ))
                        max_hold_c_cfg = int(self.config.get('risk', {}).get(
                            'boom_max_hold_candles' if 'BOOM' in sym_up_chk else 'crash_max_hold_candles',
                            self.config.get('risk', {}).get('max_hold_candles_synthetics', 3)
                        ))
                        max_hold_secs = float(max_hold_c_cfg) * 60
                        
                        # Spread buffer check: account for broker spread
                        spread_buffer = 0.0
                        try:
                            import MetaTrader5 as mt5
                            mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                            t = mt5.symbol_info_tick(mapped_sym)
                            if t and t.ask > t.bid:
                                spread_buffer = t.ask - t.bid
                        except Exception:
                            spread_buffer = 1.5

                        # Pure net recovery (current_price is already Ask for short / Bid for long, so spread is already accounted for!)
                        net_rec = (entry_p - current_price) if position_side == 'short' else (current_price - entry_p)
                        rec_pts = net_rec
                        
                        if rec_pts >= min_rec:
                            should_close = True
                            exit_reason = f"SNIPE TARGET REACHED: Net +{rec_pts:.2f} pts >= {min_rec:.1f} pts (Spread already covered: {spread_buffer:.2f})"
                        elif elapsed_secs >= max_hold_secs:
                            should_close = True
                            exit_reason = f"TIMED EXIT: Held for {int(elapsed_secs)}s ({int(max_hold_secs/60)} candles). Net: {rec_pts:+.2f} pts. Cutting to avoid next spike."
                        elif sl_price and ((position_side == 'short' and current_price >= sl_price) or (position_side == 'long' and current_price <= sl_price)):
                            should_close = True
                            exit_reason = f"CATASTROPHIC STOP-LOSS HIT @ {current_price:.2f}"
                    else:
                        # Non-spike assets (Step Index, Forex, etc.)
                        if "STEP" in symbol.upper():
                            # Aggressive 3-Tier Profit-Lock & Dynamic Trailing Engine for Step Index
                            profit_pts = (current_price - entry_p) if position_side == 'long' else (entry_p - current_price)

                            be_trigger = float(self.config.get('risk', {}).get('step_index_be_trigger_points', 1.2))
                            be_lock = float(self.config.get('risk', {}).get('step_index_be_lock_points', 0.1))
                            tier2_trigger = float(self.config.get('risk', {}).get('step_index_tier2_trigger_points', 2.4))
                            tier2_lock = float(self.config.get('risk', {}).get('step_index_tier2_lock_points', 1.0))
                            trail_trigger = float(self.config.get('risk', {}).get('step_index_trail_trigger_points', 3.2))
                            trail_dist = float(self.config.get('risk', {}).get('step_index_trail_dist_points', 1.5))
                            trail_step = float(self.config.get('risk', {}).get('step_index_trail_step_points', 0.3))

                            current_sl = position_info.get('sl_price')

                            # Tier 1: Instant Risk Eraser (e.g. at +1.8 pts -> move SL to entry + 0.3, 100% risk-free)
                            is_be_locked = False
                            if current_sl is not None:
                                if position_side == 'long' and current_sl >= entry_p:
                                    is_be_locked = True
                                elif position_side == 'short' and current_sl <= entry_p:
                                    is_be_locked = True

                            if profit_pts >= be_trigger and not is_be_locked and not position_info.get('be_set', False):
                                new_sl = round(entry_p + be_lock, 2) if position_side == 'long' else round(entry_p - be_lock, 2)
                                if hasattr(self.executor, 'modify_position') and order_id:
                                    self.executor.modify_position(symbol, order_id, new_sl)
                                position_info['sl_price'] = new_sl
                                sl_price = new_sl
                                position_info['be_set'] = True
                                self.monitor.logger.info(
                                    f"[{symbol}] TIER-1 BREAK-EVEN LOCKED at +{profit_pts:.1f} pts! "
                                    f"SL moved to {new_sl:.2f} (entry: {entry_p:.2f}). Trade is now 100% RISK-FREE."
                                )

                            # Tier 2: Early Profit Lockdown (e.g. at +3.0 pts -> secure +1.5 pts in guaranteed cash)
                            is_tier2_locked = False
                            if current_sl is not None:
                                if position_side == 'long' and current_sl >= (entry_p + tier2_lock - 0.1):
                                    is_tier2_locked = True
                                elif position_side == 'short' and current_sl <= (entry_p - tier2_lock + 0.1):
                                    is_tier2_locked = True

                            if profit_pts >= tier2_trigger and not is_tier2_locked and not position_info.get('tier2_set', False):
                                t2_sl = round(entry_p + tier2_lock, 2) if position_side == 'long' else round(entry_p - tier2_lock, 2)
                                if hasattr(self.executor, 'modify_position') and order_id:
                                    self.executor.modify_position(symbol, order_id, t2_sl)
                                position_info['sl_price'] = t2_sl
                                sl_price = t2_sl
                                position_info['tier2_set'] = True
                                self.monitor.logger.info(
                                    f"[{symbol}] TIER-2 PROFIT LOCKDOWN at +{profit_pts:.1f} pts! "
                                    f"SL advanced to {t2_sl:.2f} (Secured +{tier2_lock:.1f} pts guaranteed profit)."
                                )

                            # Tier 3: Aggressive Dynamic Trailing Ratchet (e.g. at >= +4.0 pts -> trail 2.0 pts behind price, 0.3 pt step)
                            if profit_pts >= trail_trigger:
                                trail_sl = round(current_price - trail_dist, 2) if position_side == 'long' else round(current_price + trail_dist, 2)
                                current_sl = position_info.get('sl_price')
                                should_update = False
                                if position_side == 'long':
                                    if current_sl is None or trail_sl >= (current_sl + trail_step):
                                        should_update = True
                                else:  # short
                                    if current_sl is None or trail_sl <= (current_sl - trail_step):
                                        should_update = True

                                if should_update:
                                    if hasattr(self.executor, 'modify_position') and order_id:
                                        self.executor.modify_position(symbol, order_id, trail_sl)
                                    position_info['sl_price'] = trail_sl
                                    sl_price = trail_sl
                                    locked_gain = abs(trail_sl - entry_p)
                                    self.monitor.logger.info(
                                        f"[{symbol}] AGGRESSIVE TRAILING SL ADVANCED: Profit +{profit_pts:.1f} pts! "
                                        f"New SL: {trail_sl:.2f} (Guaranteed +{locked_gain:.1f} pts locked)."
                                    )

                            # Parabolic SAR Wave Reversal Exit (5-Minute):
                            # Ride the 5M wave and step out gracefully upon appearance of the first reverse dot on 5M!
                            psar_exit_enabled = self.config.get('risk', {}).get('step_index_psar_exit_enabled', True)
                            if psar_exit_enabled and not should_close:
                                df_step = None
                                if use_mt5:
                                    try:
                                        mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                                        rates = mt5.copy_rates_from_pos(mapped_sym, mt5.TIMEFRAME_M5, 0, 30)
                                        if rates is not None and len(rates) >= 10:
                                            df_step = pd.DataFrame(rates)
                                            df_step.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
                                    except Exception:
                                        df_step = None

                                if df_step is None:
                                    df_step = getattr(self, 'current_df_map', {}).get(symbol)

                                if df_step is not None and len(df_step) >= 10:
                                    is_rev, dot_cnt, sar_lvl = self.step_index_strategy.check_psar_reversal(df_step, position_side)
                                    if is_rev:
                                        should_close = True
                                        opp_dir = "Bearish" if position_side == 'long' else "Bullish"
                                        exit_reason = (
                                            f"PARABOLIC SAR REVERSAL (5M): First {opp_dir} Dot #{dot_cnt} appeared @ {sar_lvl:.1f}! "
                                            f"Stepping out gracefully to bank +{profit_pts:.2f} pts profit / protect wave."
                                        )

                        if position_side == 'long':
                            if sl_price and current_price <= sl_price:
                                should_close = True
                                exit_reason = f"STOP-LOSS HIT @ {current_price:.4f} (SL: {sl_price:.4f})"
                            elif tp_price and current_price >= tp_price:
                                should_close = True
                                exit_reason = f"TAKE-PROFIT HIT @ {current_price:.4f} (TP: {tp_price:.4f})"
                        else:  # short
                            if sl_price and current_price >= sl_price:
                                should_close = True
                                exit_reason = f"STOP-LOSS HIT @ {current_price:.4f} (SL: {sl_price:.4f})"
                            elif tp_price and current_price <= tp_price:
                                should_close = True
                                exit_reason = f"TAKE-PROFIT HIT @ {current_price:.4f} (TP: {tp_price:.4f})"
                        
                        # Forex Break-Even Shield (Server-Verified Dynamic +1.0R BE for 4-Engine Portfolio, or fixed pip fallback)
                        forex_keywords = ['EUR', 'GBP', 'USD', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
                        is_forex = any(curr in symbol.upper() for curr in forex_keywords)
                        use_be_flag = position_info.get('use_be', True)
                        if is_forex and use_be_flag and not position_info.get('be_locked', False):
                            is_jpy = 'JPY' in symbol.upper()
                            pip_sz = 0.01 if is_jpy else 0.0001
                            digits = 3 if is_jpy else 5
                            entry_p = self.entry_prices.get(symbol, position_info.get('entry_price', current_price))
                            be_trig_p = position_info.get('be_trigger_price')
                            be_lock_p = position_info.get('be_lock_price')
                            should_lock_be = False
                            if be_trig_p is not None and be_lock_p is not None:
                                should_lock_be = (current_price >= be_trig_p) if position_side == 'long' else (current_price <= be_trig_p)
                                new_sl = round(float(be_lock_p), digits)
                            else:
                                profit_pips = (current_price - entry_p) / pip_sz if position_side == 'long' else (entry_p - current_price) / pip_sz
                                be_trigger = float(self.config.get('risk', {}).get('forex_be_trigger_pips', 15.0))
                                be_lock = float(self.config.get('risk', {}).get('forex_be_lock_pips', 2.0))
                                if profit_pips >= be_trigger:
                                    should_lock_be = True
                                    new_sl = round(entry_p + (be_lock * pip_sz), digits) if position_side == 'long' else round(entry_p - (be_lock * pip_sz), digits)
                            if should_lock_be:
                                modified_ok = True
                                if hasattr(self.executor, 'modify_position') and order_id:
                                    modified_ok = self.executor.modify_position(symbol, order_id, new_sl)
                                if modified_ok:
                                    position_info['sl_price'] = new_sl
                                    position_info['be_locked'] = True
                                    profit_pips_now = abs(current_price - entry_p) / pip_sz
                                    self.monitor.logger.info(
                                        f"[{symbol}] SERVER-VERIFIED FOREX BREAK-EVEN LOCKED at +{profit_pips_now:.1f} pips! "
                                        f"MT5 SL moved to {new_sl} (entry: {entry_p}). Trade is now 100% RISK-FREE!"
                                    )
                                    self.monitor.alerts.send_alert(
                                        subject=f"BREAK-EVEN LOCKED: {symbol}",
                                        message=f"{symbol} moved +{profit_pips_now:.1f} pips! MT5 SL moved to {new_sl} (Entry: {entry_p}). Trade is now risk-free.",
                                        level="INFO",
                                        tags="shield",
                                    )

                        # Universal Parabolic SAR Opposite-Dot Momentum Reversal Wave Exit (BTCUSD & Forex):
                        is_psar_exit = (
                            ("BTC" in symbol.upper() and bool(self.config.get('risk', {}).get('btcusd_psar_exit_enabled', True))) or
                            (is_forex and bool(self.config.get('risk', {}).get('forex_psar_exit_enabled', True)))
                        )
                        if not should_close and is_psar_exit:
                            try:
                                from utils.psar import calculate_psar
                                df_sym = getattr(self, 'current_df_map', {}).get(symbol)
                                if df_sym is None or len(df_sym) < 10:
                                    if use_mt5:
                                        mapped_sym = self.executor._map_symbol(symbol) if hasattr(self.executor, '_map_symbol') else symbol
                                        rates = mt5.copy_rates_from_pos(mapped_sym, mt5.TIMEFRAME_M5, 0, 30)
                                        if rates is not None and len(rates) >= 10:
                                            df_sym = pd.DataFrame(rates)
                                            df_sym.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)

                                if df_sym is not None and len(df_sym) >= 10:
                                    sym_psar = calculate_psar(df_sym['High'].values, df_sym['Low'].values, df_sym['Close'].values)
                                    held_candles = self.position_candle_count.get(symbol, 0)
                                    # Allow trade to breathe for at least 1 candle before reverse dot can close it
                                    if held_candles >= 1:
                                        if position_side == 'long' and sym_psar['bearish']:
                                            should_close = True
                                            exit_reason = (
                                                f"PARABOLIC SAR WAVE EXIT: First Bearish Dot #{sym_psar['dot_count']} appeared @ {sym_psar['sar']:.4f}! "
                                                f"Closing LONG to bank wave profit/protect capital."
                                            )
                                        elif position_side == 'short' and sym_psar['bullish']:
                                            should_close = True
                                            exit_reason = (
                                                f"PARABOLIC SAR WAVE EXIT: First Bullish Dot #{sym_psar['dot_count']} appeared @ {sym_psar['sar']:.4f}! "
                                                f"Closing SHORT to bank wave profit/protect capital."
                                            )
                            except Exception as e:
                                self.monitor.logger.warning(f"[{symbol}] Error checking PSAR wave exit: {e}")
                    
                    # Execute close if triggered
                    if should_close:
                        self.monitor.logger.warning(f"[{symbol}] {exit_reason}")
                        
                        qty = position_info['qty']
                        close_side = OrderSide.SELL if position_side == 'long' else OrderSide.BUY
                        
                        try:
                            order = None
                            is_paper = isinstance(self.executor, PaperTradingExecutor)
                            if hasattr(self.executor, 'close_position') and (self.market_type in ['forex', 'synthetics', 'dual'] or is_paper):
                                if is_paper and hasattr(self.executor, 'set_price'):
                                    self.executor.set_price(symbol, current_price)
                                success = self.executor.close_position(symbol, position_info.get('order_id'))
                                if success:
                                    order = Order(id=str(position_info.get('order_id')), symbol=symbol, side=close_side, quantity=qty, order_type="market", status=OrderStatus.FILLED, filled_price=current_price)
                                else:
                                    broker_name = "Paper Trading" if is_paper else "MT5"
                                    self.monitor.logger.error(f"[{symbol}] Failed to close position #{position_info.get('order_id')} on {broker_name}. NOT submitting reverse order (hedging prevention).")
                            elif self.market_type not in ['forex', 'synthetics', 'dual']:
                                order = self.executor.submit_order(symbol, close_side, qty, order_type="market")
                            
                            if order and order.status == OrderStatus.FILLED:
                                # Calculate PnL
                                entry = self.entry_prices.get(symbol, current_price)
                                if position_side == 'long':
                                    pnl = (current_price - entry) * qty
                                else:
                                    pnl = (entry - current_price) * qty
                                
                                if symbol.upper() in BoomCrash900CooldownStrategy.SUPPORTED_SYMBOLS:
                                    self.bc900_strategy.record_pnl(pnl)
                                    self.monitor.logger.info(f"[{symbol}] BC900 Isolated Daily PnL: ${self.bc900_strategy.daily_pnl:+.2f}")
                                elif symbol.upper() in ForexMultiEngineStrategy.SUPPORTED_SYMBOLS:
                                    self.forex_portfolio.record_pnl(pnl)
                                    self.monitor.logger.info(
                                        f"[{symbol}] FXBot Isolated Daily PnL: ${self.forex_portfolio.daily_pnl:+.2f} "
                                        f"(Daily Loss Limit: -${self.forex_portfolio.daily_loss_limit:.2f})"
                                    )
                                    if self.forex_portfolio.should_notify_daily_halt():
                                        _, halt_msg = self.forex_portfolio.check_daily_halt()
                                        self.monitor.alerts.send_alert(
                                            subject="FXBOT DAILY LOSS SHIELD TRIGGERED",
                                            message=halt_msg,
                                            level="WARNING",
                                            tags="shield,warning",
                                        )
                                else:
                                    if pnl < 0 and ("BOOM" in symbol.upper() or "CRASH" in symbol.upper()):
                                        cd_mins = float(self.config.get('risk', {}).get('post_loss_cooldown_minutes', 10.0))
                                        self.post_loss_cooldowns[symbol] = datetime.now() + timedelta(minutes=cd_mins)
                                        self.monitor.logger.warning(
                                            f"[{symbol}] Loss recorded (${pnl:.2f}). Activating {cd_mins:.0f}-minute post-loss cooldown to avoid double spikes."
                                        )
                                    self.daily_pnl += pnl
                                self._handle_post_trade_protections(symbol, position_side, pnl)
                                
                                trade_record = TradeRecord(
                                    timestamp=datetime.now().isoformat(),
                                    symbol=symbol,
                                    side='CLOSE',
                                    quantity=qty,
                                    price=current_price,
                                    order_id=order.id,
                                    pnl=pnl,
                                    notes=f"WebSocket Exit: {exit_reason}"
                                )
                                self.monitor.log_trade(trade_record)
                                
                                # Record result for retraining
                                self.retrainer.record_result(symbol, pnl)
                                
                                # Clear position
                                self.positions[symbol] = None
                                self.entry_prices[symbol] = 0
                                self.risk_manager.close_position(symbol, current_price)
                                
                        except Exception as e:
                            self.monitor.logger.error(f"Failed to close position for {symbol}: {e}")
                
                except Exception as e:
                    self.monitor.logger.error(f"Error checking exit for {symbol}: {e}")
                    continue

        except Exception as e:
            # Prevent one error from crashing the heartbeat
            if isinstance(e, SystemExit):
                raise e
            self.monitor.logger.error(f"Error in check_exits: {e}") 

    def check_binary_outcomes(self):
        """Asynchronously polls IQ Option for trade results to update Martingale and PnL."""
        if self.market_type != 'iqoption' or not self.pending_binary_orders:
            return
            
        import time
        completed_orders = []
        for order_id, order_info in self.pending_binary_orders.items():
            elapsed = time.time() - order_info['timestamp']
            
            expiration_seconds = self.config.get('bot', {}).get('expiration_time_minutes', 2) * 60
            if elapsed > expiration_seconds + 5:
                symbol = order_info['symbol']
                qty = order_info['qty']
                
                # FORCE CLEAR POSITION ON MAIN THREAD SO IT CAN TAKE NEW TRADES INSTANTLY
                if symbol in self.positions:
                    self.positions[symbol] = None
                self.entry_prices[symbol] = None
                completed_orders.append(order_id)
                
                # Offload buggy IQ Option API check to a fire-and-forget background thread
                def _bg_check(oid, sym, amount):
                    try:
                        # Fallback to the strict check_win_v3 which blocks but gets the result
                        res, prof = self.executor.api.check_win_v3(int(oid))
                        actual_pnl = 0.0
                        if res == 'win':
                            self.monitor.logger.info(f"[{sym}] BINARY WIN (+${prof:.2f}). Resetting Martingale.")
                            self.martingale_multiplier = 1
                            self.daily_pnl += prof
                            actual_pnl = prof
                        elif res == 'equal':
                            self.monitor.logger.info(f"[{sym}] BINARY TIE ($0). Keeping Martingale.")
                            actual_pnl = 0.0
                        else:
                            self.monitor.logger.warning(f"[{sym}] BINARY LOSS (-${amount:.2f}). Doubling Martingale.")
                            self.martingale_multiplier = min(self.martingale_multiplier * 2.0, 8.0)
                            self.daily_pnl -= amount
                            actual_pnl = -amount

                        if self.daily_profit_target > 0 and self.daily_pnl >= self.daily_profit_target:
                            self.trading_halted = True
                            self.monitor.logger.info(
                                f"DAILY PROFIT TARGET HIT: ${self.daily_pnl:+.2f} "
                                f"(target ${self.daily_profit_target:.2f}). "
                                "Trading paused until the next trading day."
                            )
                        elif self.daily_loss_limit > 0 and self.daily_pnl <= -self.daily_loss_limit:
                            self.trading_halted = True
                            self.monitor.logger.warning(
                                f"DAILY LOSS LIMIT HIT: ${self.daily_pnl:+.2f} "
                                f"(limit ${self.daily_loss_limit:.2f}). "
                                "Trading paused until the next trading day."
                            )
                            
                        # UPDATE DATABASE
                        self.monitor.update_trade(str(oid), actual_pnl)
                        
                        # SAVE STATE & NOTIFY WS
                        self.save_state()
                        self._notify_dashboard()
                        
                    except Exception as e:
                        self.monitor.logger.error(f"Error checking binary win: {e}")
                        

                import threading
                t = threading.Thread(target=_bg_check, args=(order_id, symbol, qty))
                t.daemon = True
                t.start()
                    
        for oid in completed_orders:
            if oid in self.pending_binary_orders:
                del self.pending_binary_orders[oid]

    def _notify_dashboard(self):
        """Send a quick HTTP ping to api.py to trigger a WebSocket broadcast."""
        try:
            import requests
            requests.post("http://127.0.0.1:5000/api/internal/notify", timeout=1)
        except:
            pass

    def start(self):
        """
        Main execution loop (Smart Loop).
        - Tick interval: 1 second
        - Analysis interval: 5 minutes (approx)
        """
        self.monitor.logger.info("Bot started in Smart Loop Mode. Ticking every 1s...")
        print("="*60)
        print("  OPERATION $100 : WEEKLY CHALLENGE")
        print("="*60)
        
        try:
            from database import Database
            db = Database()
            weekly_pnl = db.get_weekly_pnl()
            remaining = 100.0 - weekly_pnl
            
            print(f"  Current Weekly Profit : ${weekly_pnl:.2f}")
            if remaining > 0:
                print(f"  Target Remaining      : ${remaining:.2f} to hit $100")
            else:
                print(f"  Target Achieved!      : +${abs(remaining):.2f} OVER GOAL!")
        except Exception as e:
            print(f"  Could not load weekly goal stats: {e}")
            
        print("="*60)
        print(f"Bot started. Press Ctrl+C to stop.")
        
        last_analysis_time = 0
        
        while True:
            try:
                # 1. Check for manual commands
                # Inline command processing logic directly here to ensure it works
                if os.path.exists('command.json'):
                    try:
                        with open('command.json', 'r') as f:
                            cmd_data = json.load(f)
                        
                        cmd = cmd_data.get('command', 'RUN')
                        
                        if cmd == 'STOP':
                            # self.monitor.logger.info("PAUSED by user command. Waiting...")
                            time.sleep(2)
                            continue
                            
                        elif cmd == 'MANUAL_TRADE':
                            # Execute manual trade if parameters provided
                            params = cmd_data.get('params', {})
                            self.monitor.logger.info(f"Executing Manual Trade: {params}")
                            # Reset command to prevent double execution
                            with open('command.json', 'w') as f:
                                json.dump({"command": "RUN", "timestamp": datetime.now().isoformat()}, f)
                            
                            # Execute
                            try:
                                # Quick implementation of manual trade
                                symbol = params.get('symbol')
                                side = params.get('side') # BUY/SELL
                                qty = float(params.get('qty', 0.01))
                                
                                if symbol and side:
                                    order_side = OrderSide.BUY if side.upper() == 'BUY' else OrderSide.SELL
                                    self.executor.submit_order(symbol, order_side, qty, order_type="market")
                                    self.monitor.logger.info(f"Manual {side} order for {symbol} submitted.")
                            except Exception as e:
                                self.monitor.logger.error(f"Manual trade failed: {e}")
                                
                    except Exception as e:
                        pass # self.monitor.logger.error(f"Command error: {e}")

                # 1.5 Check IQ Option Connection
                if self.market_type == 'iqoption' and hasattr(self.executor, 'api'):
                    if not self.executor.api.check_connect():
                        self.monitor.logger.warning("IQ Option API disconnected. Attempting to reconnect...")
                        try:
                            import threading
                            t = threading.Thread(target=self.executor.api.connect)
                            t.start()
                            t.join(timeout=10)
                            if t.is_alive():
                                self.monitor.logger.error("API Reconnection in main loop timed out!")
                        except Exception as e:
                            self.monitor.logger.error(f"Reconnection failed: {e}")

                # 2. Safety / Exit Checks (Every tick)
                self.check_exits()
                self.check_binary_outcomes()
                
                # 3. Main Analysis (1m for synthetics/M1 BC900; 5m aligned for M5 BC900 + Forex Portfolio)
                now = datetime.now()
                bc900_cfg_loop = self.config.get('boom_crash_900', {})
                bc900_m1_active = bool(bc900_cfg_loop.get('enabled', False)) and str(bc900_cfg_loop.get('timeframe', 'M5')).upper() == 'M1'
                if self.market_type == 'synthetics' or bc900_m1_active:
                    # Trigger cleanly right after every M1 candle close (seconds 1..6)
                    is_candle_close = (1 <= now.second <= 6)
                    stale_limit = 65
                    debounce_limit = 45
                elif self.market_type == 'forex' and (bool(self.config.get('forex_portfolio', {}).get('enabled', False)) or bool(bc900_cfg_loop.get('enabled', False))):
                    # Align tightly to every 5m close (:00, :05, :10, :15...) so M5 BC900 + M30/H1 Forex trigger at +2s
                    is_candle_close = (now.minute % 5 == 0 and 2 <= now.second <= 8)
                    stale_limit = 315
                    debounce_limit = 60
                else:
                    is_candle_close = (now.minute % 2 == 0 and now.second < 5)
                    stale_limit = 120
                    debounce_limit = 60
                is_startup = (last_analysis_time == 0)
                is_stale = (time.time() - last_analysis_time > stale_limit)
                
                if is_candle_close or is_startup or is_stale:
                    if is_startup or (time.time() - last_analysis_time > debounce_limit): 
                        self.monitor.logger.info(f"Triggering Analysis Cycle at {now.strftime('%H:%M:%S')}")
                        self.run_trading_cycle()
                        last_analysis_time = time.time()
                
                # 4. Sleep
                time.sleep(1)
                
            except KeyboardInterrupt:
                self.monitor.logger.info("Bot stopped by user")
                
                # Disconnect WebSocket
                if self.websocket_client:
                    self.websocket_client.disconnect()
                
                # Final Report
                print(self.monitor.get_status())
                break
            except Exception as e:
                self.monitor.logger.error(f"Critical Loop Error: {e}")
                time.sleep(5)


from utils.config_loader import load_config

if __name__ == "__main__":
    if not os.path.exists('config.json'):
        print("Config file not found.")
        sys.exit(1)
        
    config = load_config()
        
    bot = TradingBot(config)
    bot.start()
