import importlib.util
import BUtils
import numpy as np
import math

NAN = float('nan')

def get_module_method(filename, method_name):
      spec = importlib.util.spec_from_file_location("module", filename)
      module = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(module)
      method = getattr(module, method_name)
      return method

def load_transformer(global_data, node, run_class):
    processor_path = BUtils.get_compulsory_attr(node, "processor", run_class)
    Class = get_module_method(processor_path, run_class)
    t = Class()
    t.create(global_data, node)
    return t


def load_transformers(global_data, node, run_class):
    transformers = []
    if (node is None): return transformers
    for child in node.findall(run_class): transformers.append(load_transformer(global_data, child, run_class))
    return transformers

def load_alpha_module(global_data, node, run_class = "Alpha"):
    id = BUtils.get_compulsory_attr(node, "id", run_class)
    processor_path = BUtils.get_compulsory_attr(node, "processor", id)
    AlphaClass = get_module_method(processor_path, run_class)
    alp = AlphaClass()
    alp.id = id
    alp.booksize = float(node.get("booksize", "1e+6"))
    alp.create(global_data, node)
    alp.transformers = load_transformers(global_data, node.find("Transforms"), "Transform")
    return alp

def load_trade_module(global_data, node, run_class):
    id = BUtils.get_compulsory_attr(node, "id", run_class)
    processor_path = BUtils.get_compulsory_attr(node, "processor", id)
    Class = get_module_method(processor_path, run_class)
    obj = Class()
    obj.create(global_data, node)
    return obj

def search_options(node, options):
    for key, value in node.items():
        vals = value.split(";")
        if (len(vals) <= 1): continue
        options.append((node, key, vals))
    for child in node: search_options(child, options)


def run_alpha(a, start_di, end_di, global_data):
    alpha_size = len(a.alpha)
    BUtils.reset_pos_file(a)
    
    for ii in range(alpha_size): a.prev_alpha[ii] = 0

    for di in range(start_di, end_di+1):
        for ii in range(alpha_size): a.alpha[ii] = NAN
        a.generate(di)
        for t in a.transformers: t.transform(a.alpha)
        BUtils.scale_to_booksize(a.alpha, a.booksize)
        a.pnl_trade.calculate(di, a)
        BUtils.gen_pos_file(a, a.dates[di], global_data)

        for ii in range(alpha_size): a.prev_alpha[ii] = a.alpha[ii]
        

def check_alpha_pass(stat, min_ir, min_return, min_margin):
    n = stat.num_days
    ret = stat.total_pnl / stat.total_booksize * 365
    margin = stat.total_pnl / stat.total_trade * 10000
    tvr = stat.total_trade / stat.total_booksize
    ir = 0
    if (n > 1):
        avg_pnl = stat.total_pnl / n
        var = (stat.total_pnl_2 - n * avg_pnl * avg_pnl) / (n-1)
        std = math.sqrt(var)
        ir = avg_pnl / std
    ret *= 100
    tvr *= 100

    alp_pass = ((ret > min_return) and (ir > min_ir) and (margin > min_margin))
    if ((-ret > min_return) and (-ir > min_ir) and (-margin > min_margin)): alp_pass = True
    return alp_pass, ret, tvr, margin, ir

def print_xml_node(fo, node, n):
    for i in range(n): fo.write("\t")
    fo.write("<" + node.tag)
    for key, value in node.items(): fo.write(" " + key + "=\"" + value + "\"")
    children = []
    for child in node: children.append(child)
    if (len(children) == 0):
        fo.write("/>\n")
        return
    fo.write(">\n")
    for child in children: print_xml_node(fo, child, n+1)
    for i in range(n): fo.write("\t")
    fo.write("</" + node.tag + ">\n")

    

def export_xml_config(node, filename):
    fo = open(filename, "w")
    print_xml_node(fo, node, 1)
    fo.close()

def sim_run(global_data, sim_node):
    # mode = int(sim_node.get("mode", 0)) # mode=0 run without saving state, mode=1 save alpha state to continue next time
    min_ir = float(sim_node.get("min_ir", 0.0))
    min_return = float(sim_node.get("min_return", 0.0))
    min_margin = float(sim_node.get("min_margin", 0.0))
    config_dir = sim_node.get("config_dir", "./configs")

    # dates = global_data["dates"]
    start_di = global_data["start_sim_di"]
    end_di = global_data["end_sim_di"]

    alpha_size = len(global_data["tickers"])
    mem_alpha = np.zeros((alpha_size), dtype=np.float32)
    mem_prev_alpha = np.zeros((alpha_size), dtype=np.float32)

    trade_node = sim_node.find("TradeModules").find("Trade")
    all_alpha_node = sim_node.find("AlphaModules")
    for node in all_alpha_node.findall("Alpha"):
        base_id = BUtils.get_compulsory_attr(node, "id", "Alpha") + "_"
        options = []
        search_options(node, options)
        n = len(options)
        v_max = [0] * n
        for i in range(n): v_max[i] = len(options[i][2]) - 1
        v_id = [0] * n
        alpha_cc = 0
        while True:
            alpha_id = base_id + str(alpha_cc)
            node.set("id", alpha_id)
            output_msg = alpha_id
            for i in range(n):
                xml_node, key, vals = options[i]
                xml_node.set(key, vals[v_id[i]])
                output_msg += " " + key + "=" + vals[v_id[i]]
            
            # run_alpha
            alp = load_alpha_module(global_data, node)
            alp.alpha = mem_alpha
            alp.prev_alpha = mem_prev_alpha
            alp.pnl_trade = load_trade_module(global_data, trade_node, "Trade")
            
            run_alpha(alp, start_di, end_di, global_data)
            alp_pass, ret, tvr, margin, ir = check_alpha_pass(alp.pnl_trade, min_ir, min_return, min_margin)

            output_msg += " --> ret=%0.1f tvr=%0.1f margin=%0.1f ir=%0.3f" % (ret, tvr, margin, ir) 
            output_msg += " --> "
            if (alp_pass):
                output_msg += "PASS"
            else:
                output_msg += "FAIL"
            
            print(output_msg)
            if (alp_pass):
                export_xml_config(node, config_dir + "/" + alpha_id + ".xml")
                alp.pnl_trade.alpha_id = alpha_id
                alp.pnl_trade.finish()

            i = n-1
            while (i >= 0):
                if (v_id[i] < v_max[i]): break
                i -= 1
            if (i < 0): break
            alpha_cc += 1
            v_id[i] += 1
            for j in range(i+1, n): v_id[j] = 0












    
    

        