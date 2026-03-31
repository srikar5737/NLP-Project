import sqlglot
from sqlglot import exp

def _build_tree(node):
    if isinstance(node, exp.Expression):
        children = []
        for arg_key in node.arg_types:
            child = node.args.get(arg_key)
            if isinstance(child, list):
                for c in child:
                    if isinstance(c, exp.Expression):
                        children.append(_build_tree(c))
            elif isinstance(child, exp.Expression):
                children.append(_build_tree(child))
            # skip booleans and None
            elif child is not None and not isinstance(child, bool):
                children.append({"type": f"Value:{child}", "children": []})

        node_type = node.key
        if isinstance(node, exp.Identifier):
            node_type = f"{node.key}:{node.name}"

        return {"type": node_type, "children": children}
    else:
        return {"type": str(node), "children": []}

def parse_sql_to_tree(sql):
    parsed = sqlglot.parse_one(sql)
    return _build_tree(parsed)