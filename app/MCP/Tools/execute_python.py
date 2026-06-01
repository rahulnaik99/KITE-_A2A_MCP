import numpy as np
import json
import pandas as pd

def execute_python(code: str) -> str:
    """
    Execute Python code for technical indicator calculations.
    Available libraries: numpy (as np), pandas (as pd), json.
    
    Args:
        code: Python code to execute. Must use print() to output results.
    Returns:
        String output from the code execution or error message.
    
    Example usage:
        code = '''
import pandas as pd
import numpy as np

# Sample OHLC data
data = {'close': [100, 102, 101, 105, 107]}
df = pd.DataFrame(data)

# Calculate 3-period EMA
ema = df['close'].ewm(span=3, adjust=False).mean()
print(f"EMA: {ema.iloc[-1]:.2f}")
        '''
    """
    try:
        # Restricted globals - only safe libraries
        safe_globals = {
            'np': np,
            'pd': pd,
            'json': json,
            '__builtins__': {
                'print': print,
                'len': len,
                'range': range,
                'enumerate': enumerate,
                'zip': zip,
                'list': list,
                'dict': dict,
                'str': str,
                'int': int,
                'float': float,
                'round': round,
                'min': min,
                'max': max,
                'sum': sum,
                'abs': abs,
            }
        }
        
        # Capture print output
        from io import StringIO
        import sys
        old_stdout = sys.stdout
        sys.stdout = captured_output = StringIO()
        
        # Execute code
        exec(code, safe_globals)
        
        # Get output
        sys.stdout = old_stdout
        result = captured_output.getvalue()
        
        if not result.strip():
            return "Code executed successfully but produced no output. Use print() to display results."
        
        return result
        
    except Exception as e:
        return f"Error executing code: {type(e).__name__}: {str(e)}"

