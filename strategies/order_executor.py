"""
Order Execution Module for the AI Trading Bot.

Handles order creation, submission, and tracking.
Supports both paper trading (simulation) and live trading (Alpaca API).
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    """Represents a trading order."""
    id: str
    symbol: str
    side: OrderSide
    quantity: float
    order_type: str  # 'market', 'limit'
    limit_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_price: Optional[float] = None
    filled_at: Optional[datetime] = None


class OrderExecutor(ABC):
    """Abstract base class for order execution."""

    @abstractmethod
    def submit_order(self, symbol: str, side: OrderSide, quantity: int,
                     order_type: str = "market", limit_price: Optional[float] = None,
                     stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Order:
        pass

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        pass
    
    @abstractmethod
    def get_order_status(self, order_id: str) -> OrderStatus:
        pass
    
    @abstractmethod
    def get_position(self, symbol: str) -> dict:
        pass
    
    @abstractmethod
    def get_account(self) -> dict:
        pass

    @abstractmethod
    def get_open_positions(self) -> list:
        pass

    def close_position(self, symbol: str, order_id: Optional[str] = None) -> bool:
        """Close an open position. For binary options, this sells the option early."""
        pass

    def modify_position(self, symbol: str, order_id: str, stop_loss: float, take_profit: Optional[float] = None) -> bool:
        """Modify SL and TP of an open position."""
        return False


class PaperTradingExecutor(OrderExecutor):
    """
    Paper trading executor for testing without real money.
    Simulates order execution instantly at current price.
    """
    
    def __init__(self, initial_capital: float = 10000):
        self.cash = initial_capital
        self.initial_capital = initial_capital
        self.paper_trading = True # Interface compatibility
        self.positions = {}  # symbol -> {qty, avg_price, sl, tp}
        self.orders = {}
        self.order_counter = 0
        self.current_prices = {}  # symbol -> price (must be updated externally)
        
    def set_price(self, symbol: str, price: float):
        """Update the current price for a symbol and check for SL/TP triggers."""
        self.current_prices[symbol] = price
        self._check_triggers(symbol, price)
        
    def _check_triggers(self, symbol: str, price: float):
        """Check for stop-loss or take-profit triggers for a given symbol."""
        if symbol not in self.positions:
            return

        pos = self.positions[symbol]
        if pos['qty'] == 0:
            return

        triggered = False
        if pos.get('stop_loss') and price <= pos['stop_loss']:
            logger.info(f"[PAPER] Stop-loss triggered for {symbol} at ${price:.2f}")
            triggered = True
        elif pos.get('take_profit') and price >= pos['take_profit']:
            logger.info(f"[PAPER] Take-profit triggered for {symbol} at ${price:.2f}")
            triggered = True
            
        if triggered:
            self.submit_order(symbol, OrderSide.SELL, pos['qty'], stop_loss=None, take_profit=None)

    def submit_order(self, symbol: str, side: OrderSide, quantity: int,
                     order_type: str = "market", limit_price: Optional[float] = None,
                     stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Order:
        """Submit a paper order (executed immediately for market orders)."""
        
        self.order_counter += 1
        order_id = f"PAPER-{self.order_counter}"
        
        # Get current price
        price = self.current_prices.get(symbol, limit_price or 100.0)
        
        # Create order
        order = Order(
            id=order_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        # Execute immediately for market orders (paper trading)
        if order_type == "market":
            success = self._execute_order(order, price)
            if success:
                order.status = OrderStatus.FILLED
                order.filled_price = price
                order.filled_at = datetime.now()
                # Don't log fills for trigger-based sells to avoid confusion
                if "triggered" not in order.id:
                    logger.info(f"[PAPER] Order filled: {side.value} {quantity} {symbol} @ ${price:.2f}")
            else:
                order.status = OrderStatus.REJECTED
                logger.warning(f"[PAPER] Order rejected: Insufficient funds/shares")
        
        self.orders[order_id] = order
        return order
    
    def _execute_order(self, order: Order, price: float) -> bool:
        """Execute the order and update positions/cash using CFD margin model."""
        symbol = order.symbol
        if symbol not in self.positions:
            self.positions[symbol] = {'qty': 0.0, 'avg_price': 0.0, 'stop_loss': None, 'take_profit': None}
            
        pos = self.positions[symbol]
        current_qty = pos.get('qty', 0.0)
        signed_order_qty = order.quantity if order.side == OrderSide.BUY else -order.quantity
        new_qty = current_qty + signed_order_qty

        # Detect if we are closing/reducing an existing position
        is_closing = (current_qty > 0 and signed_order_qty < 0) or (current_qty < 0 and signed_order_qty > 0)
        
        if is_closing:
            # Closing portion: realizes PnL directly without requiring full notional cash
            closing_qty = min(abs(current_qty), order.quantity)
            if current_qty > 0:
                pnl = (price - pos.get('avg_price', price)) * closing_qty
            else:
                pnl = (pos.get('avg_price', price) - price) * closing_qty
            
            self.cash += pnl
            logger.info(f"[PAPER] Closed {closing_qty:.2f} of {symbol} @ ${price:.2f}. Realized PnL: ${pnl:.2f}. New Balance: ${self.cash:.2f}")

            # Check if flipping position
            if (current_qty > 0 and new_qty < 0) or (current_qty < 0 and new_qty > 0):
                pos['avg_price'] = price
            elif abs(new_qty) < 1e-9:
                pos['avg_price'] = 0.0
        else:
            # Opening new or adding to existing position
            leverage = getattr(self, 'leverage', 100.0)
            req_margin = (price * order.quantity) / leverage
            if self.cash <= 0:
                logger.warning(f"[PAPER] Order rejected: Account depleted (Cash: ${self.cash:.2f})")
                return False

            total_val = abs(current_qty) * pos.get('avg_price', 0.0) + order.quantity * price
            if abs(new_qty) > 1e-9:
                pos['avg_price'] = total_val / abs(new_qty)
            else:
                pos['avg_price'] = 0.0

        pos['order_id'] = order.id
        pos['qty'] = new_qty
        
        # Update SL/TP only if provided in new order
        if order.stop_loss: pos['stop_loss'] = order.stop_loss
        if order.take_profit: pos['take_profit'] = order.take_profit
        
        # Cleanup if flat
        if abs(new_qty) < 1e-9:
            if symbol in self.positions:
                del self.positions[symbol]
        
        return True
    
    def close_position(self, symbol: str, order_id: Optional[str] = None, price: Optional[float] = None) -> bool:
        """Close an open position for paper trading."""
        if price is not None:
            self.current_prices[symbol] = price
            
        if symbol in self.positions:
            pos = self.positions[symbol]
            qty = abs(pos.get('qty', 0))
            if qty > 1e-9:
                side = OrderSide.SELL if pos.get('qty', 0) > 0 else OrderSide.BUY
                order = self.submit_order(symbol, side, qty, order_type="market")
                return order.status == OrderStatus.FILLED
            else:
                del self.positions[symbol]
                return True
        return True

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        if order_id in self.orders and self.orders[order_id].status == OrderStatus.PENDING:
            self.orders[order_id].status = OrderStatus.CANCELLED
            return True
        return False
    
    def get_order_status(self, order_id: str) -> OrderStatus:
        """Get order status."""
        if order_id in self.orders:
            return self.orders[order_id].status
        return OrderStatus.REJECTED
    
    def get_position(self, symbol: str) -> dict:
        """Get position for a symbol."""
        return self.positions.get(symbol, {'qty': 0, 'avg_price': 0})
    
    def get_account(self) -> dict:
        """Get account summary using CFD unrealized PnL model."""
        unrealized_pnl = 0.0
        for sym, pos in self.positions.items():
            qty = pos.get('qty', 0.0)
            if abs(qty) > 1e-9:
                curr_p = self.current_prices.get(sym, pos.get('avg_price', 0.0))
                entry_p = pos.get('avg_price', 0.0)
                if qty > 0:
                    unrealized_pnl += (curr_p - entry_p) * qty
                else:
                    unrealized_pnl += (entry_p - curr_p) * abs(qty)

        total_equity = self.cash + unrealized_pnl
        return {
            'cash': self.cash,
            'position_value': unrealized_pnl,
            'total_equity': total_equity,
            'initial_capital': self.initial_capital,
            'total_return_pct': ((total_equity - self.initial_capital) / self.initial_capital) * 100 if self.initial_capital else 0.0
        }

    def get_open_positions(self) -> list:
        """Return a list of open positions."""
        positions_list = []
        for symbol, pos_data in self.positions.items():
            if pos_data and pos_data.get('qty', 0) != 0:
                positions_list.append({
                    "symbol": symbol,
                    "qty": abs(pos_data['qty']),
                    "side": "long" if pos_data['qty'] > 0 else "short",
                    "entry_price": pos_data.get('avg_price', 0),
                    "order_id": pos_data.get('order_id', "PAPER-1"),
                    "sl_price": pos_data.get('stop_loss'),
                    "tp_price": pos_data.get('take_profit')
                })
        return positions_list

    def modify_position(self, symbol: str, order_id: str, stop_loss: float, take_profit: Optional[float] = None) -> bool:
        """Modify SL/TP of an open paper position."""
        if symbol in self.positions:
            self.positions[symbol]['stop_loss'] = stop_loss
            if take_profit is not None:
                self.positions[symbol]['take_profit'] = take_profit
            return True
        return False


class AlpacaExecutor(OrderExecutor):
    """
    Live trading executor using Alpaca API.
    Requires APCA_API_KEY_ID and APCA_API_SECRET_KEY environment variables.
    """
    
    def __init__(self, paper: bool = True):
        """
        Args:
            paper: If True, use Alpaca paper trading. If False, use live trading.
        """
        try:
            import alpaca_trade_api as tradeapi
        except ImportError:
            raise ImportError("Please install alpaca-trade-api: pip install alpaca-trade-api")
        
        api_key = os.environ.get('APCA_API_KEY_ID')
        api_secret = os.environ.get('APCA_API_SECRET_KEY')
        
        if not api_key or not api_secret:
            raise ValueError("Alpaca API keys not found. Set APCA_API_KEY_ID and APCA_API_SECRET_KEY")
        
        base_url = 'https://paper-api.alpaca.markets' if paper else 'https://api.alpaca.markets'
        
        self.api = tradeapi.REST(api_key, api_secret, base_url, api_version='v2')
        self.paper = paper
        logger.info(f"Connected to Alpaca ({'Paper' if paper else 'LIVE'} trading)")
        
    def submit_order(self, symbol: str, side: OrderSide, quantity: int,
                     order_type: str = "market", limit_price: Optional[float] = None,
                     stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Order:
        """Submit order to Alpaca."""
        order_data = {
            'symbol': symbol,
            'qty': quantity,
            'side': side.value,
            'type': order_type,
            'time_in_force': 'day'
        }
        if order_type == 'limit':
            order_data['limit_price'] = limit_price

        if stop_loss is not None or take_profit is not None:
            order_data['order_class'] = 'bracket'
            order_data['stop_loss'] = {'stop_price': stop_loss}
            order_data['take_profit'] = {'limit_price': take_profit}

        try:
            alpaca_order = self.api.submit_order(**order_data)
            
            order = Order(
                id=alpaca_order.id,
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=order_type,
                limit_price=limit_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                status=OrderStatus.PENDING
            )
            
            logger.info(f"[ALPACA] Order submitted: {side.value} {quantity} {symbol}")
            return order
            
        except Exception as e:
            logger.error(f"[ALPACA] Order failed: {e}")
            return Order(
                id="ERROR",
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=order_type,
                status=OrderStatus.REJECTED
            )
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel order on Alpaca."""
        try:
            self.api.cancel_order(order_id)
            return True
        except Exception as e:
            logger.error(f"[ALPACA] Cancel failed: {e}")
            return False
    
    def get_order_status(self, order_id: str) -> OrderStatus:
        """Get order status from Alpaca."""
        try:
            order = self.api.get_order(order_id)
            status_map = {
                'new': OrderStatus.PENDING,
                'filled': OrderStatus.FILLED,
                'partially_filled': OrderStatus.PARTIAL,
                'cancelled': OrderStatus.CANCELLED,
                'rejected': OrderStatus.REJECTED
            }
            return status_map.get(order.status, OrderStatus.PENDING)
        except Exception:
            return OrderStatus.REJECTED
    
    def get_position(self, symbol: str) -> dict:
        """Get position from Alpaca."""
        try:
            pos = self.api.get_position(symbol)
            return {'qty': int(pos.qty), 'avg_price': float(pos.avg_entry_price)}
        except Exception:
            return {'qty': 0, 'avg_price': 0}
    
    def get_account(self) -> dict:
        """Get account from Alpaca."""
        try:
            account = self.api.get_account()
            return {
                'cash': float(account.cash),
                'position_value': float(account.long_market_value),
                'total_equity': float(account.equity),
                'buying_power': float(account.buying_power)
            }
        except Exception as e:
            logger.error(f"[ALPACA] Get account failed: {e}")
            return {}

    def get_open_positions(self) -> list:
        """Get all open positions from Alpaca."""
        positions_list = []
        try:
            portfolio = self.api.list_positions()
            for position in portfolio:
                positions_list.append({
                    "symbol": position.symbol,
                    "qty": float(position.qty),
                    "side": position.side,
                    "entry_price": float(position.avg_entry_price)
                })
        except Exception as e:
            logger.error(f"[ALPACA] Failed to get open positions: {e}")
        return positions_list

class OandaExecutor(OrderExecutor):

    """

    Live trading executor using OANDA API.

    Requires OANDA_ACCOUNT_ID and OANDA_ACCESS_TOKEN environment variables.

    """

    def __init__(self, account_id: str, access_token: str, practice: bool = True):

        """

        Args:

            account_id: OANDA account ID.

            access_token: OANDA API access token.

            practice: If True, use OANDA practice (demo) account.

        """

        try:

            import oandapyV20.endpoints.orders as orders

            import oandapyV20.endpoints.accounts as accounts

            import oandapyV20.endpoints.positions as positions

            from oandapyV20 import API

        except ImportError:

            raise ImportError("Please install oandapyV20: pip install oandapyV20")



        self.account_id = account_id

        self.access_token = access_token

        self.practice = practice

        

        if not self.account_id or not self.access_token:

            raise ValueError("OANDA account ID and access token are required.")



        environment = "practice" if practice else "live"

        self.api = API(access_token=self.access_token, environment=environment)

        

        self.orders_api = orders

        self.accounts_api = accounts

        self.positions_api = positions



        logger.info(f"Connected to OANDA ({'Practice' if practice else 'LIVE'} trading)")



    def submit_order(self, symbol: str, side: OrderSide, quantity: int,
                     order_type: str = "market", limit_price: Optional[float] = None,
                     stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Order:
        """Submit order to OANDA."""
        oanda_instrument = symbol.replace("/", "_") # OANDA uses "_" instead of "/"

        order_data = {
            "order": {
                "units": str(quantity) if side == OrderSide.BUY else str(-quantity),
                "instrument": oanda_instrument,
                "timeInForce": "FOK", # Fill Or Kill
                "type": order_type.upper(),
                "positionFill": "DEFAULT"
            }
        }

        if order_type == 'limit' and limit_price:
            order_data['order']['price'] = str(limit_price)

        if stop_loss:
            order_data['order']['stopLossOnFill'] = {'price': str(stop_loss)}
        if take_profit:
            order_data['order']['takeProfitOnFill'] = {'price': str(take_profit)}

        r = self.orders_api.OrderCreate(self.account_id, data=order_data)

        try:
            self.api.request(r)
            response = r.response
            
            order_id = response.get('orderCreateTransaction', {}).get('id')
            if order_id:
                return Order(
                    id=order_id,
                    symbol=symbol,
                    side=side,
                    quantity=quantity,
                    order_type=order_type,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    status=OrderStatus.FILLED # OANDA FOK orders are either filled or rejected
                )
            else:
                 logger.error(f"[OANDA] Order failed: {response}")
                 return self._create_rejected_order(symbol, side, quantity, order_type)
        except Exception as e:
            logger.error(f"[OANDA] Order failed: {e}")
            return self._create_rejected_order(symbol, side, quantity, order_type)



    def _create_rejected_order(self, symbol, side, quantity, order_type):

        return Order(

            id="ERROR",

            symbol=symbol,

            side=side,

            quantity=quantity,

            order_type=order_type,

            status=OrderStatus.REJECTED

        )



    def cancel_order(self, order_id: str) -> bool:

        """Cancel order on OANDA. Not applicable for FOK orders."""

        logger.warning("[OANDA] Cancel order is not applicable for 'Fill Or Kill' orders.")

        return False



    def get_order_status(self, order_id: str) -> OrderStatus:

        """Get order status from OANDA."""

        r = self.orders_api.OrderDetails(self.account_id, orderID=order_id)

        try:

            self.api.request(r)

            state = r.response.get('order', {}).get('state')

            status_map = {

                'PENDING': OrderStatus.PENDING,

                'FILLED': OrderStatus.FILLED,

                'CANCELLED': OrderStatus.CANCELLED,

                'REJECTED': OrderStatus.REJECTED,

            }

            return status_map.get(state, OrderStatus.REJECTED)

        except Exception:

            return OrderStatus.REJECTED



    def get_position(self, symbol: str) -> dict:

        """Get position from OANDA."""

        oanda_instrument = symbol.replace("/", "_")

        r = self.positions_api.PositionDetails(self.account_id, instrument=oanda_instrument)

        try:

            self.api.request(r)

            position = r.response.get('position', {})

            long_qty = int(position.get('long', {}).get('units', 0))

            short_qty = int(position.get('short', {}).get('units', 0))

            

            if long_qty > 0:

                return {'qty': long_qty, 'avg_price': float(position.get('long',{}).get('averagePrice',0))}

            elif short_qty > 0:

                 return {'qty': -short_qty, 'avg_price': float(position.get('short',{}).get('averagePrice',0))}

            else:

                return {'qty': 0, 'avg_price': 0}

        except Exception:

            return {'qty': 0, 'avg_price': 0}



        def get_account(self) -> dict:



            """Get account from OANDA."""



            r = self.accounts_api.AccountSummary(self.account_id)



            try:



                self.api.request(r)



                account = r.response.get('account', {})



                return {



                    'cash': float(account.get('balance', 0)),



                    'position_value': float(account.get('positionValue', 0)),



                    'total_equity': float(account.get('NAV', 0)),



                    'buying_power': float(account.get('marginAvailable', 0))



                }



            except Exception as e:



                logger.error(f"[OANDA] Get account failed: {e}")



                return {}



    



        def get_open_positions(self) -> list:



            """Get all open positions from OANDA."""



            positions_list = []



            r = self.accounts_api.AccountDetails(self.account_id)



            try:



                self.api.request(r)



                account_details = r.response



                open_positions = account_details.get('account', {}).get('positions', [])



                for position in open_positions:



                    instrument = position['instrument']



                    # OANDA provides separate 'long' and 'short' objects



                    if 'long' in position and int(position['long']['units']) != 0:



                        pos_data = position['long']



                        positions_list.append({



                            "symbol": instrument.replace("_", "/"),



                            "qty": float(pos_data['units']),



                            "side": "long",



                            "entry_price": float(pos_data.get('averagePrice', 0))



                        })



                    if 'short' in position and int(position['short']['units']) != 0:



                        pos_data = position['short']



                        positions_list.append({



                            "symbol": instrument.replace("_", "/"),



                            "qty": abs(float(pos_data['units'])),



                            "side": "short",



                            "entry_price": float(pos_data.get('averagePrice', 0))



                        })



            except Exception as e:



                logger.error(f"[OANDA] Failed to get open positions: {e}")



            return positions_list



class MT5Executor(OrderExecutor):

    """

    Live trading executor using MetaTrader 5 API.

    Requires MetaTrader5 library and a running MT5 terminal.

    """

    def __init__(self, login: int, password: str, server: str):

        try:

            import MetaTrader5 as mt5

        except ImportError:

            raise ImportError("Please install MetaTrader5: pip install MetaTrader5")



        self.login = login

        self.password = password

        self.server = server
        self.paper_trading = "Demo" in server or "demo" in server



        if not mt5.initialize(login=self.login, password=self.password, server=self.server):

            logger.error(f"MT5 initialization failed, error code: {mt5.last_error()}")

            raise ConnectionError("Could not connect to MetaTrader 5 terminal.")

        logger.info(f"Connected to MetaTrader 5 account {self.login} on server {self.server}")
        t_info = mt5.terminal_info()
        if t_info is not None and not t_info.trade_allowed:
            logger.warning("======================================================================")
            logger.warning("[ACTION REQUIRED] MetaTrader 5 'Algo Trading' button is turned OFF!")
            logger.warning("Orders WILL BE REJECTED (retcode 10027) until you click 'Algo Trading'")
            logger.warning("in the top toolbar of MetaTrader 5 so the icon turns GREEN.")
            logger.warning("======================================================================")

    def _map_symbol(self, symbol: str) -> str:
        """Map common short codes to MT5 full names."""
        mapping = {
            "R_75": "Volatility 75 Index",
            "R_100": "Volatility 100 Index",
            "R_50": "Volatility 50 Index",
            "R_25": "Volatility 25 Index",
            "R_10": "Volatility 10 Index",
            "CRASH500": "Crash 500 Index",
            "CRASH1000": "Crash 1000 Index",
            "BOOM500": "Boom 500 Index",
            "BOOM1000": "Boom 1000 Index",
            "BOOM300": "Boom 300 Index",
            "CRASH300": "Crash 300 Index"
        }
        return mapping.get(symbol, symbol)



    def _create_rejected_order(self, symbol, side, quantity, order_type):
        return Order(
            id="ERROR",
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            status=OrderStatus.REJECTED
        )

    def submit_order(self, symbol: str, side: OrderSide, quantity: int,
                     order_type: str = "market", limit_price: Optional[float] = None,
                     stop_loss: Optional[float] = None, take_profit: Optional[float] = None,
                     comment: Optional[str] = None, magic: Optional[int] = None) -> Order:
        import MetaTrader5 as mt5
        
        # Map symbol name
        symbol = self._map_symbol(symbol)
        
        # Prepare the request
        if not mt5.symbol_select(symbol, True):
            logger.error(f"[MT5] Failed to select symbol {symbol}")
            return self._create_rejected_order(symbol, side, quantity, order_type)

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error(f"[MT5] Failed to get tick info for {symbol}")
            return self._create_rejected_order(symbol, side, quantity, order_type)

        # Ensure SL/TP respect broker minimum stops_level so Deriv never rejects valid orders
        sym_info = mt5.symbol_info(symbol)
        min_stop_dist = 0.0
        digits = 4
        if sym_info is not None:
            digits = sym_info.digits
            min_stop_dist = (sym_info.trade_stops_level * sym_info.point) + (50 * sym_info.point)

        # Prepare the request (MT5 enforces 31-char ASCII max on order comment)
        safe_comment = "".join(ch for ch in (comment or "FXBot_Auto") if 32 <= ord(ch) < 127)[:31]
        safe_magic = int(magic) if magic is not None else 400100
        price = tick.ask if side == OrderSide.BUY else tick.bid
        ref_close_price = tick.bid if side == OrderSide.BUY else tick.ask
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(quantity),
            "type": mt5.ORDER_TYPE_BUY if side == OrderSide.BUY else mt5.ORDER_TYPE_SELL,
            "price": price,
            "type_filling": mt5.ORDER_FILLING_FOK,
            "deviation": 20,
            "magic": safe_magic,
            "comment": safe_comment,
            "type_time": mt5.ORDER_TIME_GTC,
        }

        if stop_loss:
            sl_val = float(stop_loss)
            if min_stop_dist > 0:
                if side == OrderSide.SELL and sl_val < ref_close_price + min_stop_dist:
                    sl_val = round(ref_close_price + min_stop_dist, digits)
                elif side == OrderSide.BUY and sl_val > ref_close_price - min_stop_dist:
                    sl_val = round(ref_close_price - min_stop_dist, digits)
            request["sl"] = round(sl_val, digits)
        if take_profit:
            tp_val = float(take_profit)
            if min_stop_dist > 0:
                if side == OrderSide.SELL and tp_val > ref_close_price - min_stop_dist:
                    tp_val = round(ref_close_price - min_stop_dist, digits)
                elif side == OrderSide.BUY and tp_val < ref_close_price + min_stop_dist:
                    tp_val = round(ref_close_price + min_stop_dist, digits)
            request["tp"] = round(tp_val, digits)

        # Execute the order
        result = mt5.order_send(request)

        if result is None:
            logger.error(f"[MT5] order_send returned None for {symbol}. Last error: {mt5.last_error()}")
            return self._create_rejected_order(symbol, side, quantity, order_type)

        # Check for MT5 Algo Trading disabled by client (10027) - do NOT retry without SL/TP
        if result.retcode == 10027:
            logger.error(
                "[MT5] [ACTION REQUIRED] Order rejected (retcode=10027): 'Algo Trading' is DISABLED in MetaTrader 5! "
                "Open MetaTrader 5 and click the 'Algo Trading' button in the top toolbar so it turns GREEN."
            )
            return self._create_rejected_order(symbol, side, quantity, order_type)

        # Only retry without server-side TP/SL if broker rejected due to INVALID_STOPS (10016)
        # For Boom/Crash, keep SL protection intact by widening SL instead of dropping it
        if result.retcode == 10016 and ("sl" in request or "tp" in request):
            is_spike = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
            if is_spike:
                logger.warning(f"[MT5] Invalid stops (10016) on {symbol}. Retrying with widened server-side SL (check_exits manages TP)...")
                req_safe = request.copy()
                req_safe.pop("tp", None)
                safe_sl_dist = max(min_stop_dist * 1.5, 5.0)
                req_safe["sl"] = round(ref_close_price + safe_sl_dist, digits) if side == OrderSide.SELL else round(ref_close_price - safe_sl_dist, digits)
                result = mt5.order_send(req_safe)
            else:
                logger.warning(f"[MT5] Order with SL/TP rejected (retcode={result.retcode}, comment={result.comment}). Retrying market order without server-side SL/TP (check_exits will manage)...")
                req_clean = request.copy()
                req_clean.pop("sl", None)
                req_clean.pop("tp", None)
                result = mt5.order_send(req_clean)

        if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"[MT5] Order placed successfully: {side.value} {quantity} {symbol} @ {result.price}")
            return Order(
                id=str(result.order),
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=order_type,
                stop_loss=request.get("sl", stop_loss),
                take_profit=request.get("tp", take_profit),
                status=OrderStatus.FILLED,
                filled_price=result.price
            )
        else:
            rc = result.retcode if result is not None else "None"
            cm = result.comment if result is not None else str(mt5.last_error())
            logger.error(f"[MT5] Order failed, retcode={rc}, comment={cm}")
            return Order(
                id="ERROR",
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=order_type,
                status=OrderStatus.REJECTED
            )



    def cancel_order(self, order_id: str) -> bool:

        import MetaTrader5 as mt5

        request = {

            "action": mt5.TRADE_ACTION_REMOVE,

            "order": int(order_id),

            "comment": "cancel order",

        }

        result = mt5.order_send(request)

        if result.retcode == mt5.TRADE_RETCODE_DONE:

            logger.info(f"[MT5] Order {order_id} cancelled successfully.")

            return True

        else:

            logger.error(f"[MT5] Order {order_id} cancellation failed, retcode={result.retcode}")

            return False



    def get_order_status(self, order_id: str) -> OrderStatus:

        import MetaTrader5 as mt5

        orders = mt5.orders_get(ticket=int(order_id))

        if orders is None:

            return OrderStatus.REJECTED # Order not found

        

        order = orders[0]

        status_map = {

            mt5.ORDER_STATE_STARTED: OrderStatus.PENDING,

            mt5.ORDER_STATE_PLACED: OrderStatus.PENDING,

            mt5.ORDER_STATE_PARTIAL: OrderStatus.PARTIAL,

            mt5.ORDER_STATE_FILLED: OrderStatus.FILLED,

            mt5.ORDER_STATE_CANCELED: OrderStatus.CANCELLED,

            mt5.ORDER_STATE_REJECTED: OrderStatus.REJECTED,

            mt5.ORDER_STATE_EXPIRED: OrderStatus.CANCELLED, # Treat expired as cancelled

        }

        return status_map.get(order.state, OrderStatus.PENDING)



    def get_position(self, symbol: str) -> dict:

        import MetaTrader5 as mt5

        positions = mt5.positions_get(symbol=symbol)

        if positions is None or len(positions) == 0:

            return {'qty': 0, 'avg_price': 0}

        

        # Assuming only one position per symbol for simplicity

        pos = positions[0]

        return {'qty': pos.volume_current if pos.type == mt5.POSITION_TYPE_BUY else -pos.volume_current, 'avg_price': pos.price_open}



    def get_position(self, symbol: str) -> dict:

        import MetaTrader5 as mt5

        positions = mt5.positions_get(symbol=symbol)

        if positions is None or len(positions) == 0:

            return {'qty': 0, 'avg_price': 0}

        

        # Assuming only one position per symbol for simplicity

        pos = positions[0]

        return {'qty': pos.volume_current if pos.type == mt5.POSITION_TYPE_BUY else -pos.volume_current, 'avg_price': pos.price_open}



    def get_account(self) -> dict:

        import MetaTrader5 as mt5

        account_info = mt5.account_info()

        if account_info is None:

            logger.error("Failed to get MT5 account info.")

            return {}

        

        return {

            'cash': account_info.balance,

            'position_value': account_info.margin, # Margin can be used as a proxy for position value

            'total_equity': account_info.equity,

            'buying_power': account_info.margin_free

        }



    def get_open_positions(self) -> list:

        """Get all open positions from MetaTrader 5."""

        import MetaTrader5 as mt5

        positions_list = []

        

        # Invert the mapping from _map_symbol to find the short name if possible

        reverse_mapping = {v: k for k, v in self._get_symbol_mapping().items()}



        try:

            positions = mt5.positions_get()

            if positions is None:

                return []



            for pos in positions:

                # Use the shorter, internal symbol name if available

                symbol_name = reverse_mapping.get(pos.symbol, pos.symbol)

                

                positions_list.append({
                    "symbol": symbol_name,
                    "qty": float(pos.volume),
                    "side": "long" if pos.type == mt5.POSITION_TYPE_BUY else "short",
                    "entry_price": float(pos.price_open),
                    "order_id": str(pos.ticket),
                    "sl_price": float(pos.sl) if getattr(pos, 'sl', 0) > 0 else None,
                    "tp_price": float(pos.tp) if getattr(pos, 'tp', 0) > 0 else None
                })

        except Exception as e:

            logger.error(f"[MT5] Failed to get open positions: {e}")

        return positions_list

    def close_position(self, symbol: str, order_id: Optional[str] = None) -> bool:
        """Close a specific position by ticket on MT5."""
        import MetaTrader5 as mt5
        
        if not order_id:
            logger.error(f"[MT5] Cannot close position without order_id (ticket number) for {symbol}")
            return False
            
        try:
            ticket = int(order_id)
        except ValueError:
            logger.error(f"[MT5] Invalid order_id format for ticket: {order_id}")
            return False
            
        symbol_mapped = self._map_symbol(symbol)
        position = mt5.positions_get(ticket=ticket)
        
        if not position or len(position) == 0:
            logger.warning(f"[MT5] Position {ticket} not found or already closed.")
            return True
            
        pos = position[0]
        tick = mt5.symbol_info_tick(symbol_mapped)
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket,
            "symbol": symbol_mapped,
            "volume": pos.volume,
            "type": mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY,
            "price": tick.bid if pos.type == mt5.POSITION_TYPE_BUY else tick.ask,
            "type_filling": mt5.ORDER_FILLING_FOK,
            "deviation": 50,
            "comment": "python script close"
        }
        
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"[MT5] Position {ticket} closed successfully.")
            return True

        # If rejected (e.g. price moved), retry once with fresh tick
        tick_fresh = mt5.symbol_info_tick(symbol_mapped)
        if tick_fresh:
            request["price"] = tick_fresh.bid if pos.type == mt5.POSITION_TYPE_BUY else tick_fresh.ask
            result = mt5.order_send(request)
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"[MT5] Position {ticket} closed successfully on retry.")
                return True

        logger.error(f"[MT5] Failed to close position {ticket}, retcode={result.retcode}, comment={result.comment}")
        return False

    def modify_position(self, symbol: str, order_id: str, stop_loss: float, take_profit: Optional[float] = None) -> bool:
        """Modify SL and TP of an open MT5 position (server-side)."""
        import MetaTrader5 as mt5
        try:
            ticket = int(order_id)
        except (ValueError, TypeError):
            return False

        symbol_mapped = self._map_symbol(symbol)
        pos = mt5.positions_get(ticket=ticket)
        if not pos or len(pos) == 0:
            return False

        sym_info = mt5.symbol_info(symbol_mapped)
        digits = sym_info.digits if sym_info is not None else 4

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": symbol_mapped,
            "sl": float(round(stop_loss, digits)),
            "tp": float(round(take_profit, digits)) if take_profit is not None else float(getattr(pos[0], 'tp', 0.0))
        }

        result = mt5.order_send(request)
        if result is None:
            logger.warning(f"[MT5] Position {ticket} SL update returned None: {mt5.last_error()}")
            return False
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"[MT5] Position {ticket} SL/TP updated: SL={round(stop_loss, digits)}")
            return True
        else:
            logger.warning(f"[MT5] Position {ticket} SL update rejected (retcode={result.retcode}, comment={result.comment})")
            return False



    def _get_symbol_mapping(self) -> dict:

        """Helper to centralize the symbol map."""

        return {

            "R_75": "Volatility 75 Index",

            "R_100": "Volatility 100 Index",

            "R_50": "Volatility 50 Index",

            "R_25": "Volatility 25 Index",

            "R_10": "Volatility 10 Index",

            "CRASH500": "Crash 500 Index",

            "CRASH1000": "Crash 1000 Index",

            "BOOM500": "Boom 500 Index",

            "BOOM1000": "Boom 1000 Index",

            "BOOM300": "Boom 300 Index",

            "CRASH300": "Crash 300 Index"
        }



class IQOptionExecutor(OrderExecutor):

    """

    Executor for IQ Option Binary Trading.

    """

    def __init__(self, email, password, account_type="PRACTICE", proxy=None, expiration_minutes=2):

        from iqoptionapi.stable_api import IQ_Option

        if proxy:
            # iqoptionapi expects proxies in the format {"http": "http://IP:PORT", "https": "http://IP:PORT"}
            self.api = IQ_Option(email, password, proxies=proxy)
            logger.info("Initializing IQ Option with Proxy Configuration.")
        else:
            self.api = IQ_Option(email, password)

        status, reason = self.api.connect()

        if not status:

            raise Exception(f"IQ Option Connection failed: {reason}")

            

        self.api.change_balance(account_type)

        self.paper_trading = (account_type == 'PRACTICE')
        self.expiration_minutes = int(expiration_minutes)

        logger.info(f"Connected to IQ Option ({account_type} account)")

        

    def submit_order(self, symbol: str, side: OrderSide, quantity: int,

                     order_type: str = "market", limit_price: Optional[float] = None,

                     stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Order:

        # Binary Options: quantity is the stake amount.

        # action is "call" or "put"

        action = "call" if side == OrderSide.BUY else "put"

        expirations_mode = self.expiration_minutes
        status, order_id = self.api.buy(quantity, symbol, action, expirations_mode)
        
        # IQ Option Restriction Bypass: If rejected, automatically attempt Fallback expirations
        if not status:
            logger.warning(f"[IQOPTION] {expirations_mode}m expiration rejected for {symbol}. Attempting fallbacks (1m, 15m)...")
            for fallback_exp in [1, 15]:
                if fallback_exp == expirations_mode: 
                    continue
                status, order_id = self.api.buy(quantity, symbol, action, fallback_exp)
                if status:
                    logger.info(f"[IQOPTION] Restriction bypassed! Successfully used {fallback_exp}m expiration fallback.")
                    break

        

        if status:

            logger.info(f"[IQOPTION] Order placed: {action.upper()} {quantity} on {symbol}")

            return Order(

                id=str(order_id),

                symbol=symbol,

                side=side,

                quantity=quantity,

                order_type="binary",

                status=OrderStatus.FILLED # Binary trades execute instantly

            )

        else:

            logger.error(f"[IQOPTION] Order failed: {order_id}")

            return Order(

                id="ERROR",

                symbol=symbol,

                side=side,

                quantity=quantity,

                order_type="binary",

                status=OrderStatus.REJECTED

            )

            

    def cancel_order(self, order_id: str) -> bool:
        logger.warning("Cancel order not supported for Binary Options.")
        return False

    def check_win(self, order_id: str) -> dict:
        """Checks if a binary options trade won or lost (NON-BLOCKING)"""
        try:
            # Non-blocking fetch of recent closed options
            result = self.api.get_optioninfo_v2(30)
            if result and 'msg' in result and 'closed_options' in result['msg']:
                for opt in result['msg']['closed_options']:
                    if opt.get('id') and opt['id'][0] == int(order_id):
                        win_status = opt.get('win', 'equal')
                        profit = (opt.get('win_amount', 0) - opt.get('amount', 0)) if win_status != 'equal' else 0
                        return {'status': True, 'profit': profit}
                        
            # If not found in closed options, the option is still open or hasn't settled
            return {'status': False, 'profit': 0}
        except Exception as e:
            logger.error(f"Failed to check win for {order_id}: {e}")
            return {'status': False, 'profit': 0}
        
    def get_order_status(self, order_id: str) -> OrderStatus:

        return OrderStatus.FILLED

        

    def get_position(self, symbol: str) -> dict:

        return {'qty': 0, 'avg_price': 0}

        

    def get_account(self) -> dict:

        import threading
        result = [None]
        def fetch_balance():
            try:
                result[0] = self.api.get_balance()
            except:
                pass
        
        t = threading.Thread(target=fetch_balance)
        t.daemon = True
        t.start()
        t.join(timeout=5.0)
        
        balance = result[0] if result[0] is not None else 0.0
        
        if t.is_alive():
            logger.error("CRITICAL: IQ Option get_balance() deadlocked! Returning 0.0 balance.")

        return {

            'cash': balance,

            'position_value': 0,

            'total_equity': balance,

            'buying_power': balance

        }

        

    def get_open_positions(self) -> list:
        return []

    def close_position(self, symbol: str, order_id: Optional[str] = None) -> bool:
        """Sell a binary option early on IQ Option."""
        if not order_id:
            logger.error(f"[IQOPTION] Cannot close position early for {symbol} without order_id.")
            return False
            
        try:
            # We must pass order_id as a list of integers to sell_option
            order_id_int = int(order_id)
            self.api.sell_option([order_id_int])
            logger.info(f"[IQOPTION] Successfully sold option {order_id} early for {symbol}.")
            return True
        except Exception as e:
            logger.error(f"[IQOPTION] Failed to sell option {order_id} early: {e}")
            return False

    def is_asset_open(self, symbol: str) -> bool:
        """Check if an asset is currently open for binary/turbo trading with a timeout."""
        try:
            import threading
            
            result = [None]
            def fetch_open_time():
                try:
                    result[0] = self.api.get_all_open_time()
                except:
                    pass
                    
            t = threading.Thread(target=fetch_open_time)
            t.daemon = True
            t.start()
            t.join(timeout=5.0) # 5 second timeout
            
            if t.is_alive() or result[0] is None:
                logger.error(f"CRITICAL: Timeout fetching open time for {symbol}. Broker API is unresponsive. Rejecting pair to save time.")
                return False # MUST return False. If the API is dead, we shouldn't waste 30 mins training!
                
            open_time = result[0]
            
            is_turbo = open_time.get('turbo', {}).get(symbol, {}).get('open', False)
            is_binary = open_time.get('binary', {}).get(symbol, {}).get('open', False)
            
            return is_turbo or is_binary
        except Exception as e:
            logger.error(f"Error checking if asset is open: {e}")
            return False
