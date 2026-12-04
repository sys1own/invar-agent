"""Symbolic (SymPy) recovery of the update law executed by a pinned kernel."""
from __future__ import annotations

import ast


def _const_int_eval(expr, int_env):
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.Name) and expr.id in int_env:
        return int_env[expr.id]
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        val = _const_int_eval(expr.operand, int_env)
        return (-val if isinstance(expr.op, ast.USub) else val) if val is not None else None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)):
        lval = _const_int_eval(expr.left, int_env)
        rval = _const_int_eval(expr.right, int_env)
        if lval is None or rval is None:
            return None
        if isinstance(expr.op, ast.Add):
            return lval + rval
        if isinstance(expr.op, ast.Sub):
            return lval - rval
        return lval * rval
    return None


def _slot(node, int_env=None):
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) or (isinstance(node.value, ast.Attribute) and node.value.attr == 'data'):
            if isinstance(node.slice, ast.Constant) and type(node.slice.value) is int:
                return node.slice.value
            if int_env:
                idx = _const_int_eval(node.slice, int_env)
                if type(idx) is int and idx >= 0:
                    return idx
    return None


def _is_zero_expr(value):
    if isinstance(value, (int, float)):
        return value == 0
    return bool(getattr(value, 'is_Number', False) and value == 0)


class _Dual:
    """First-order tangent number v + dv * eps (eps^2 = 0) for fast O(1)-depth d/dt|_0."""
    __slots__ = ('val', 'deriv')

    def __init__(self, val, deriv=0):
        self.val = val
        self.deriv = deriv

    @staticmethod
    def lift(value, sp):
        if isinstance(value, _Dual):
            return value
        return _Dual(value, sp.Integer(0))

    @staticmethod
    def value_of(value):
        return value.val if isinstance(value, _Dual) else value

    def __add__(self, other):
        o = other if isinstance(other, _Dual) else _Dual(other, 0)
        if _is_zero_expr(self.deriv) and _is_zero_expr(o.deriv):
            return _Dual(self.val + o.val, 0)
        return _Dual(self.val + o.val, self.deriv + o.deriv)

    def __radd__(self, other):
        return _Dual(other, 0).__add__(self)

    def __sub__(self, other):
        o = other if isinstance(other, _Dual) else _Dual(other, 0)
        if _is_zero_expr(self.deriv) and _is_zero_expr(o.deriv):
            return _Dual(self.val - o.val, 0)
        return _Dual(self.val - o.val, self.deriv - o.deriv)

    def __rsub__(self, other):
        return _Dual(other, 0).__sub__(self)

    def __neg__(self):
        return _Dual(-self.val, 0 if _is_zero_expr(self.deriv) else -self.deriv)

    def __mul__(self, other):
        o = other if isinstance(other, _Dual) else _Dual(other, 0)
        sd_z = _is_zero_expr(self.deriv)
        od_z = _is_zero_expr(o.deriv)
        if sd_z and od_z:
            return _Dual(self.val * o.val, 0)
        sv_z = _is_zero_expr(self.val)
        ov_z = _is_zero_expr(o.val)
        t1 = 0 if (sv_z or od_z) else self.val * o.deriv
        t2 = 0 if (ov_z or sd_z) else o.val * self.deriv
        return _Dual(self.val * o.val, t1 + t2)

    def __rmul__(self, other):
        return _Dual(other, 0).__mul__(self)

    def __truediv__(self, other):
        o = other if isinstance(other, _Dual) else _Dual(other, 0)
        sd_z = _is_zero_expr(self.deriv)
        od_z = _is_zero_expr(o.deriv)
        if sd_z and od_z:
            return _Dual(self.val / o.val, 0)
        if od_z:
            return _Dual(self.val / o.val, self.deriv / o.val)
        num = (0 if sd_z else self.deriv * o.val) - (0 if _is_zero_expr(self.val) else self.val * o.deriv)
        return _Dual(self.val / o.val, num / (o.val * o.val))

    def __rtruediv__(self, other):
        return _Dual(other, 0).__truediv__(self)

    def __pow__(self, other, sp=None):
        o = other if isinstance(other, _Dual) else _Dual(other, 0)
        sd_z = _is_zero_expr(self.deriv)
        od_z = _is_zero_expr(o.deriv)
        p = self.val ** o.val
        if sd_z and od_z:
            return _Dual(p, 0)
        if od_z:
            return _Dual(p, o.val * (self.val ** (o.val - 1)) * self.deriv)
        raise ValueError('Dual exponent requires constant/non-dt exponent or explicit log')


def _unwrap_piecewise_expr(expr, sp):
    """Strip nested Piecewise inside relational conditions cleanly when SymPy hits NaN comparisons."""
    def _unwrap(node):
        if isinstance(node, sp.Piecewise) and node.args:
            return _unwrap(node.args[-1][0])
        return node
    try:
        return expr.replace(lambda e: isinstance(e, sp.Piecewise), _unwrap)
    except (TypeError, ValueError, AttributeError):
        return expr


def _safe_piecewise(tu, cond_val, eu, sp):
    if isinstance(cond_val, bool):
        return tu if cond_val else eu
    if cond_val is sp.S.true:
        return tu
    if cond_val is sp.S.false:
        return eu
    try:
        return sp.Piecewise((tu, cond_val), (eu, True), evaluate=False)
    except TypeError:
        clean_cond = _unwrap_piecewise_expr(cond_val, sp)
        try:
            return sp.Piecewise((tu, clean_cond), (eu, True), evaluate=False)
        except TypeError:
            return eu


def _safe_cmp_piecewise(tu, lhs, op_name, rhs, eu, sp):
    if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
        py_ops = {
            'ge': lhs >= rhs,
            'le': lhs <= rhs,
            'gt': lhs > rhs,
            'lt': lhs < rhs,
        }
        return tu if py_ops[op_name] else eu
    ops = {'ge': sp.Ge, 'le': sp.Le, 'gt': sp.Gt, 'lt': sp.Lt}
    fn = ops[op_name]
    try:
        return _safe_piecewise(tu, fn(lhs, rhs, evaluate=False), eu, sp)
    except TypeError:
        try:
            return _safe_piecewise(
                tu,
                fn(_unwrap_piecewise_expr(lhs, sp), _unwrap_piecewise_expr(rhs, sp), evaluate=False),
                eu,
                sp,
            )
        except TypeError:
            return eu


def _safe_minmax(cls, *args):
    if all(isinstance(a, (int, float)) or getattr(a, 'is_Number', False) for a in args):
        return cls(*args)
    if len(args) == 2 and args[0] == args[1]:
        return args[0]
    return cls(*args, evaluate=False)


def _apply_dual_math(name, arguments, sp):
    has_dual = any(isinstance(a, _Dual) for a in arguments)
    if not has_dual:
        if name in {'_invar_sdiv', '_sdiv', 'sdiv', 'safe_div', 'div_eps'} and len(arguments) == 2:
            return arguments[0] / arguments[1]
        if name in {'logistic_sigmoid', 'sigmoid'} and len(arguments) == 1:
            return 1 / (1 + sp.exp(-arguments[0]))
        if name in {'clamp', 'clip'} and len(arguments) == 3:
            return _safe_minmax(sp.Min, _safe_minmax(sp.Max, arguments[0], arguments[1]), arguments[2])
        if name == 'min':
            return _safe_minmax(sp.Min, *arguments)
        if name == 'max':
            return _safe_minmax(sp.Max, *arguments)
        if name in {'abs', 'fabs'} and len(arguments) == 1:
            arg = arguments[0]
            if isinstance(arg, (int, float)) or getattr(arg, 'is_Number', False):
                return sp.Abs(arg)
            return sp.Abs(arg, evaluate=False)
        return getattr(sp, name)(*arguments)

    duals = [_Dual.lift(a, sp) for a in arguments]
    vals = [d.val for d in duals]
    derivs = [d.deriv for d in duals]
    if all(_is_zero_expr(d) for d in derivs):
        res = _apply_dual_math(name, vals, sp)
        return _Dual(res, sp.Integer(0))
    if name in {'_invar_sdiv', '_sdiv', 'sdiv', 'safe_div', 'div_eps'} and len(duals) == 2:
        return duals[0] / duals[1]
    if name in {'logistic_sigmoid', 'sigmoid'} and len(duals) == 1:
        sig = 1 / (1 + sp.exp(-vals[0]))
        return _Dual(sig, sig * (1 - sig) * derivs[0])
    if name in {'clamp', 'clip'} and len(duals) == 3:
        x, dx = vals[0], derivs[0]
        lo, hi = vals[1], vals[2]
        try:
            cond_clamp = sp.Or(x < lo, x > hi)
        except TypeError:
            xu = _unwrap_piecewise_expr(x, sp)
            cond_clamp = sp.Or(xu < _unwrap_piecewise_expr(lo, sp), xu > _unwrap_piecewise_expr(hi, sp))
        return _Dual(
            _safe_minmax(sp.Min, _safe_minmax(sp.Max, x, lo), hi),
            _safe_piecewise(sp.Integer(0), cond_clamp, dx, sp),
        )
    if name == 'exp' and len(duals) == 1:
        ev = sp.exp(vals[0])
        return _Dual(ev, ev * derivs[0])
    if name == 'log' and len(duals) == 1:
        return _Dual(sp.log(vals[0]), derivs[0] / vals[0])
    if name == 'log10' and len(duals) == 1:
        return _Dual(sp.log(vals[0], 10), derivs[0] / (vals[0] * sp.log(10)))
    if name == 'sqrt' and len(duals) == 1:
        sv = sp.sqrt(vals[0])
        return _Dual(sv, derivs[0] / (2 * sv))
    if name == 'sin' and len(duals) == 1:
        return _Dual(sp.sin(vals[0]), sp.cos(vals[0]) * derivs[0])
    if name == 'cos' and len(duals) == 1:
        return _Dual(sp.cos(vals[0]), -sp.sin(vals[0]) * derivs[0])
    if name == 'tan' and len(duals) == 1:
        tv = sp.tan(vals[0])
        return _Dual(tv, (1 + tv ** 2) * derivs[0])
    if name == 'tanh' and len(duals) == 1:
        tv = sp.tanh(vals[0])
        return _Dual(tv, (1 - tv ** 2) * derivs[0])
    if name == 'sinh' and len(duals) == 1:
        return _Dual(sp.sinh(vals[0]), sp.cosh(vals[0]) * derivs[0])
    if name == 'cosh' and len(duals) == 1:
        return _Dual(sp.cosh(vals[0]), sp.sinh(vals[0]) * derivs[0])
    if name in {'abs', 'fabs'} and len(duals) == 1:
        u, du = vals[0], derivs[0]
        abs_u = sp.Abs(u) if (isinstance(u, (int, float)) or getattr(u, 'is_Number', False)) else sp.Abs(u, evaluate=False)
        return _Dual(abs_u, _safe_cmp_piecewise(du, u, 'ge', 0, -du, sp))
    if name == 'min' and len(duals) >= 2:
        cur = duals[0]
        for nxt in duals[1:]:
            u, du = cur.val, cur.deriv
            v, dv = nxt.val, nxt.deriv
            m_val = _safe_minmax(sp.Min, u, v)
            m_der = du if du == dv else _safe_cmp_piecewise(du, u, 'le', v, dv, sp)
            cur = _Dual(m_val, m_der)
        return cur
    if name == 'max' and len(duals) >= 2:
        cur = duals[0]
        for nxt in duals[1:]:
            u, du = cur.val, cur.deriv
            v, dv = nxt.val, nxt.deriv
            m_val = _safe_minmax(sp.Max, u, v)
            m_der = du if du == dv else _safe_cmp_piecewise(du, u, 'ge', v, dv, sp)
            cur = _Dual(m_val, m_der)
        return cur
    raise ValueError(f'Unsupported dual function: {name}')


def _merge_conditional(cond_val, then_val, else_val, sp):
    if then_val == else_val:
        return then_val
    if isinstance(then_val, _Dual) or isinstance(else_val, _Dual):
        tu, tdu = _Dual.lift(then_val, sp).val, _Dual.lift(then_val, sp).deriv
        eu, edu = _Dual.lift(else_val, sp).val, _Dual.lift(else_val, sp).deriv
        mv = tu if tu == eu else _safe_piecewise(tu, cond_val, eu, sp)
        md = tdu if tdu == edu else _safe_piecewise(tdu, cond_val, edu, sp)
        return _Dual(mv, md)
    return _safe_piecewise(then_val, cond_val, else_val, sp)


class _SymbolicKernel:
    def __init__(self, code, slots):
        import sympy as sp
        self.sp = sp
        self.functions = {node.name: node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef)}
        self.slots = {index: sp.Symbol(name) for name, index in slots.items()}
        self.initial_slots = {}
        self.globals = {}
        self.block([node for node in ast.parse(code).body if isinstance(node, (ast.Assign, ast.AnnAssign))], self.globals)

    def _resolve_slot(self, node, environment, depth):
        static = _slot(node)
        if static is not None:
            return static
        if isinstance(node, ast.Subscript) and (
            (isinstance(node.value, ast.Attribute) and node.value.attr == 'data')
            or (isinstance(node.value, ast.Name) and node.value.id in ('buf', 'data', 'state') and not isinstance(environment.get(node.value.id), (list, tuple)))
        ):
            try:
                idx_val = _Dual.value_of(self.expression(node.slice, environment, depth))
                if (getattr(idx_val, 'is_Integer', False) or type(idx_val) is int) and int(idx_val) >= 0:
                    return int(idx_val)
            except ValueError:
                return None
        return None

    def expression(self, node, environment, depth=0):
        sp = self.sp
        if depth > 24:
            raise ValueError('Symbolic call depth exceeded')
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(environment.get(node.value.id), (list, tuple)):
            idx_val = node.slice.value if isinstance(node.slice, ast.Constant) else _Dual.value_of(self.expression(node.slice, environment, depth))
            if getattr(idx_val, 'is_Integer', False) or type(idx_val) is int:
                return environment[node.value.id][int(idx_val)]
        dyn_slot = self._resolve_slot(node, environment, depth)
        if dyn_slot is not None:
            key = ('slot', dyn_slot)
            if key in environment:
                return environment[key]
            if key in self.initial_slots:
                return self.initial_slots[key]
            return self.slots.get(dyn_slot, sp.Symbol(f'_slot_{dyn_slot}'))
        if isinstance(node, ast.Subscript):
            idx_val = node.slice.value if isinstance(node.slice, ast.Constant) else _Dual.value_of(self.expression(node.slice, environment, depth))
            if getattr(idx_val, 'is_Integer', False) or type(idx_val) is int:
                return self.expression(node.value, environment, depth)[int(idx_val)]
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return sp.true if node.value else sp.false
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'math':
            if node.attr == 'pi':
                return sp.pi
            if node.attr == 'e':
                return sp.E
            if node.attr == 'tau':
                return 2 * sp.pi
        if isinstance(node, ast.Name):
            return environment.get(node.id, sp.Symbol(node.id))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            val = self.expression(node.operand, environment, depth)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.Compare):
            left = _Dual.value_of(self.expression(node.left, environment, depth))
            comparisons = []
            relations = {ast.Gt: sp.Gt, ast.GtE: sp.Ge, ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Eq: sp.Eq, ast.NotEq: sp.Ne}
            for operation, right_node in zip(node.ops, node.comparators):
                right = _Dual.value_of(self.expression(right_node, environment, depth))
                rel_fn = relations[type(operation)]
                try:
                    cmp_expr = rel_fn(left, right)
                except TypeError:
                    cmp_expr = rel_fn(_unwrap_piecewise_expr(left, sp), _unwrap_piecewise_expr(right, sp), evaluate=False)
                if isinstance(cmp_expr, sp.Piecewise):
                    cmp_expr = rel_fn(_unwrap_piecewise_expr(left, sp), _unwrap_piecewise_expr(right, sp), evaluate=False)
                comparisons.append(cmp_expr)
                left = right
            return comparisons[0] if len(comparisons) == 1 else sp.And(*comparisons)
        if isinstance(node, ast.BoolOp):
            vals = []
            for value in node.values:
                v = self.expression(value, environment, depth)
                if isinstance(v, sp.Piecewise):
                    v = _unwrap_piecewise_expr(v, sp)
                vals.append(v)
            return (sp.And if isinstance(node.op, ast.And) else sp.Or)(*vals)
        if isinstance(node, ast.IfExp):
            cond_val = _Dual.value_of(self.expression(node.test, environment, depth))
            if cond_val in (sp.true, True):
                return self.expression(node.body, environment, depth)
            if cond_val in (sp.false, False):
                return self.expression(node.orelse, environment, depth)
            return _merge_conditional(
                cond_val,
                self.expression(node.body, environment, depth),
                self.expression(node.orelse, environment, depth),
                sp,
            )
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left, environment, depth), self.expression(node.right, environment, depth)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult):
                rv = _Dual.value_of(right)
                lv = _Dual.value_of(left)
                if isinstance(left, list) and getattr(rv, 'is_Integer', False) and 0 <= int(rv) <= 128:
                    return list(left) * int(rv)
                if isinstance(right, list) and getattr(lv, 'is_Integer', False) and 0 <= int(lv) <= 128:
                    return list(right) * int(lv)
                return left * right
            if isinstance(node.op, ast.Div): return left / right
            if isinstance(node.op, ast.Pow):
                if isinstance(left, _Dual) or isinstance(right, _Dual):
                    dl, dr = _Dual.lift(left, sp), _Dual.lift(right, sp)
                    if _is_zero_expr(dr.deriv):
                        return dl.__pow__(dr, sp)
                    return _Dual(dl.val ** dr.val, (dl.val ** dr.val) * (dr.val * dl.deriv / dl.val + sp.log(dl.val) * dr.deriv))
                return left ** right
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'math' else ''
            if name == 'len' and len(node.args) == 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Attribute) and arg0.attr == 'data':
                    return sp.Integer(max(max(self.slots.keys(), default=0) + 1, 64))
                try:
                    val0 = self.expression(arg0, environment, depth)
                    if isinstance(val0, (list, tuple)):
                        return sp.Integer(len(val0))
                except ValueError:
                    pass
                return sp.Integer(max(max(self.slots.keys(), default=0) + 1, 64))
            if name in {'isfinite', 'isnan', 'isinf'} and len(node.args) == 1:
                return sp.true if name == 'isfinite' else sp.false
            arguments = [self.expression(arg, environment, depth) for arg in node.args]
            if name in {'float', 'int'} and len(arguments) == 1:
                return arguments[0]
            if name == 'pow' and len(arguments) == 2:
                left, right = arguments
                if isinstance(left, _Dual) or isinstance(right, _Dual):
                    dl, dr = _Dual.lift(left, sp), _Dual.lift(right, sp)
                    if _is_zero_expr(dr.deriv):
                        return dl.__pow__(dr, sp)
                    return _Dual(dl.val ** dr.val, (dl.val ** dr.val) * (dr.val * dl.deriv / dl.val + sp.log(dl.val) * dr.deriv))
                return left ** right
            if name in {'_invar_sdiv', '_sdiv', 'sdiv', 'safe_div', 'div_eps', 'logistic_sigmoid', 'sigmoid', 'clamp', 'clip', 'sin', 'cos', 'tan', 'tanh', 'sinh', 'cosh', 'exp', 'log', 'log10', 'sqrt', 'abs', 'fabs', 'min', 'max'}:
                return _apply_dual_math(name, arguments, sp)
            function = environment.get(('function', name), self.functions.get(name))
            if function is not None:
                local = dict(environment)
                local.update({arg.arg: value for arg, value in zip(function.args.args, arguments)})
                result = self.block(function.body, local, depth + 1)
                environment.update({key: value for key, value in local.items() if isinstance(key, tuple) and key[0] == 'slot'})
                return result
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expression(item, environment, depth) for item in node.elts]
        raise ValueError('Unsupported symbolic expression: ' + ast.unparse(node))

    def block(self, body, environment, depth=0):
        if depth > 24:
            raise ValueError('Symbolic call depth exceeded')
        for idx_stmt, node in enumerate(body):
            if isinstance(node, ast.FunctionDef):
                environment[('function', node.name)] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                try:
                    value = self.expression(node.value, environment, depth)
                except ValueError:
                    # NF-05: Fail closed if the assignment contains an unsupported Call expression
                    if any(isinstance(sub, ast.Call) for sub in ast.walk(node.value)):
                        raise ValueError(f"SYMBOLIC_EXPRESSION_UNSUPPORTED: {ast.unparse(node.value)}")
                    continue
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    def _assign_target(tgt, val):
                        dyn_s = self._resolve_slot(tgt, environment, depth)
                        if isinstance(tgt, ast.Name):
                            environment[tgt.id] = val
                        elif dyn_s is not None:
                            environment[('slot', dyn_s)] = val
                        elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (list, tuple)) and len(tgt.elts) == len(val):
                            for sub_t, sub_v in zip(tgt.elts, val):
                                _assign_target(sub_t, sub_v)
                        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and isinstance(environment.get(tgt.value.id), list):
                            try:
                                idx_v = tgt.slice.value if isinstance(tgt.slice, ast.Constant) else _Dual.value_of(self.expression(tgt.slice, environment, depth))
                                if getattr(idx_v, 'is_Integer', False) or type(idx_v) is int:
                                    buf_list = list(environment[tgt.value.id])
                                    buf_list[int(idx_v)] = val
                                    environment[tgt.value.id] = buf_list
                            except (ValueError, IndexError):
                                pass
                    _assign_target(target, value)
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                items = None
                if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range':
                    try:
                        r_args = [int(_Dual.value_of(self.expression(a, environment, depth))) for a in node.iter.args]
                        if 1 <= len(r_args) <= 3:
                            rng = range(*r_args)
                            if len(rng) <= 64:
                                items = list(rng)
                    except (ValueError, TypeError):
                        items = None
                else:
                    try:
                        seq = self.expression(node.iter, environment, depth)
                        if isinstance(seq, (list, tuple)) and len(seq) <= 64:
                            items = list(seq)
                    except ValueError:
                        items = None
                if items is not None:
                    for item in items:
                        environment[node.target.id] = self.sp.Integer(item) if isinstance(item, int) else item
                        res = self.block(node.body, environment, depth + 1)
                        if res is not None:
                            return res
            elif isinstance(node, ast.AugAssign):
                value = self.expression(ast.BinOp(left=node.target, op=node.op, right=node.value), environment, depth)
                dyn_s = self._resolve_slot(node.target, environment, depth)
                if isinstance(node.target, ast.Name): environment[node.target.id] = value
                elif dyn_s is not None: environment[('slot', dyn_s)] = value
            elif isinstance(node, ast.If):
                # Skip single-branch zero-floor / finiteness guards (e.g. `if buf.data[0] < 0.0: buf.data[0] = 0.0`,
                # `if not math.isfinite(buf.data[0]): buf.data[0] = 0.0`) so symbolic ODE recovery captures the
                # smooth interior evolution law without 2^N Piecewise blowup, while preserving non-zero clamps.
                if (
                    not node.orelse
                    and len(node.body) == 1
                    and isinstance(node.body[0], ast.Assign)
                    and len(node.body[0].targets) == 1
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, (int, float))
                    and abs(float(node.body[0].value.value)) <= 1e-12
                ):
                    tgt_s = ast.unparse(node.body[0].targets[0])
                    if tgt_s.startswith('buf.data[') and tgt_s in ast.unparse(node.test):
                        continue
                # Take the interior positive-denominator branch for `if pool > eps:` guards (0 < eps <= 1e-7)
                if (
                    not node.orelse
                    and isinstance(node.test, ast.Compare)
                    and len(node.test.ops) == 1
                    and isinstance(node.test.ops[0], (ast.Gt, ast.GtE))
                    and isinstance(node.test.comparators[0], ast.Constant)
                    and isinstance(node.test.comparators[0].value, (int, float))
                    and 0.0 < float(node.test.comparators[0].value) <= 1e-7
                ):
                    res = self.block(node.body, environment, depth + 1)
                    if res is not None:
                        return res
                    continue
                try:
                    cond_val = _Dual.value_of(self.expression(node.test, environment, depth))
                except ValueError:
                    cond_val = None
                if cond_val in (self.sp.true, True):
                    res = self.block(node.body, environment, depth + 1)
                    if res is not None:
                        return res
                elif cond_val in (self.sp.false, False):
                    res = self.block(node.orelse, environment, depth + 1)
                    if res is not None:
                        return res
                elif cond_val is not None:
                    then_env = dict(environment)
                    then_res = self.block(node.body, then_env, depth + 1)
                    if then_res is not None:
                        else_body = node.orelse if node.orelse else body[idx_stmt + 1:]
                        else_res = self.block(else_body, dict(environment), depth + 1) if else_body else None
                        if else_res is not None:
                            return _merge_conditional(cond_val, then_res, else_res, self.sp)
                    elif not node.orelse:
                        for k, tv in then_env.items():
                            if isinstance(k, tuple) and k[0] != 'slot':
                                continue
                            if k not in environment:
                                environment[k] = tv
                            elif environment[k] != tv and not isinstance(tv, list):
                                environment[k] = _merge_conditional(cond_val, tv, environment[k], self.sp)
                        continue
                    else:
                        else_env = dict(environment)
                        else_res = self.block(node.orelse, else_env, depth + 1)
                        if else_res is None:
                            for k in (set(then_env) | set(else_env)):
                                if isinstance(k, tuple) and k[0] != 'slot':
                                    continue
                                tv = then_env.get(k, environment.get(k))
                                ev = else_env.get(k, environment.get(k))
                                if tv is not None and ev is not None and not isinstance(tv, list) and not isinstance(ev, list):
                                    environment[k] = _merge_conditional(cond_val, tv, ev, self.sp)
                                elif tv is not None and k not in environment:
                                    environment[k] = tv
                            continue
            elif isinstance(node, ast.Return) and node.value is not None:
                return self.expression(node.value, environment, depth)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Name) and (call.func.id in self.functions or ('function', call.func.id) in environment):
                    self.expression(call, environment, depth + 1)
        return None

    def updates(self, states):
        driver = self.functions.get('simulation_step')
        if driver is None:
            return {}
        environment = {**self.globals, 'dt': self.sp.Symbol('_dt')}
        if len(driver.args.args) > 1:
            environment[driver.args.args[1].arg] = environment['dt']
        self.block(driver.body, environment)
        return {name: environment[('slot', index)] for index, symbol in self.slots.items()
                if (name := str(symbol)) in states and ('slot', index) in environment}

    def zero_dt_profile(self, states):
        """Return (rhs_dict, zero_dt_updates_dict, written_slots) via O(steps) dual evaluation without _dt blowup."""
        sp = self.sp
        driver = self.functions.get('simulation_step')
        if driver is None:
            return {}, {}, set()
        self.initial_slots = {('slot', index): _Dual(symbol, sp.Integer(0)) for index, symbol in self.slots.items()}
        environment = {**self.globals, 'dt': _Dual(sp.Integer(0), sp.Integer(1))}
        if len(driver.args.args) > 1:
            environment[driver.args.args[1].arg] = environment['dt']
        try:
            self.block(driver.body, environment)
        finally:
            self.initial_slots = {}
        rhs, vals, written = {}, {}, set()
        for index, symbol in self.slots.items():
            key = ('slot', index)
            if key not in environment:
                continue
            written.add(str(symbol))
            if str(symbol) not in states:
                continue
            v = environment[key]
            dval = v.deriv if isinstance(v, _Dual) else sp.Integer(0)
            rhs[str(symbol)] = sp.Integer(0) if _is_zero_expr(dval) else dval
            vals[str(symbol)] = _Dual.value_of(v)
        return rhs, vals, written

    def derivatives(self, states):
        sp = self.sp
        if 'simulation_step' in self.functions:
            driver = self.functions['simulation_step']
            self.initial_slots = {('slot', index): _Dual(symbol, sp.Integer(0)) for index, symbol in self.slots.items()}
            environment = {**self.globals, 'dt': _Dual(sp.Integer(0), sp.Integer(1))}
            if len(driver.args.args) > 1:
                environment[driver.args.args[1].arg] = environment['dt']
            try:
                self.block(driver.body, environment)
                # Detect clock slot(s) incremented by dt (buf.data[k] = buf.data[k] + dt) not in states
                clock_symbols = set()
                for key, val in environment.items():
                    if not (isinstance(key, tuple) and key[0] == 'slot'):
                        continue
                    index = key[1]
                    symbol = self.slots.get(index, sp.Symbol(f'_slot_{index}'))
                    if str(symbol) not in states and isinstance(val, _Dual) and val.val == symbol and val.deriv == 1:
                        clock_symbols.add(index)
                if any(str(self.slots.get(idx)) != 't' for idx in clock_symbols):
                    self.initial_slots = {
                        ('slot', index): _Dual(sp.Symbol('t') if index in clock_symbols else symbol, sp.Integer(0))
                        for index, symbol in self.slots.items()
                    }
                    for index in clock_symbols:
                        self.initial_slots[('slot', index)] = _Dual(sp.Symbol('t'), sp.Integer(0))
                    environment = {**self.globals, 'dt': _Dual(sp.Integer(0), sp.Integer(1))}
                    if len(driver.args.args) > 1:
                        environment[driver.args.args[1].arg] = environment['dt']
                    self.block(driver.body, environment)
            finally:
                self.initial_slots = {}
            out = {}
            for index, symbol in self.slots.items():
                name = str(symbol)
                if name in states and ('slot', index) in environment:
                    val = environment[('slot', index)]
                    dval = val.deriv if isinstance(val, _Dual) else sp.Integer(0)
                    out[name] = sp.Integer(0) if _is_zero_expr(dval) else dval
            return out, 'simulation_step'
        ordered = [symbol for index,symbol in sorted(self.slots.items()) if str(symbol) in states]
        parameters = [symbol for index,symbol in sorted(self.slots.items()) if str(symbol) not in states]
        for function in self.functions.values():
            if any(isinstance(node, ast.Return) and isinstance(node.value, (ast.List, ast.Tuple)) for node in function.body):
                environment = {}
                arguments = function.args.args
                for arg in arguments:
                    if arg.arg in {'t', 'time'}:
                        environment[arg.arg] = sp.Symbol('t')
                    elif arg.arg in {'params', 'parameters', 'p'}:
                        environment[arg.arg] = parameters
                    else:
                        environment[arg.arg] = ordered
                try:
                    result = self.block(function.body, environment)
                    if isinstance(result, list) and len(result)==len(states):
                        return dict(zip(map(str,ordered), result)), function.name
                except ValueError:
                    pass
        return {}, None
