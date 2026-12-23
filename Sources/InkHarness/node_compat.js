// A small text-only CommonJS facade. Never load host modules or evaluate files.
(() => {
  "use strict";
  const root = "/workspace";
  const { read, write, list, stat } = fs;
  function string(s) {
    if (typeof s !== "string" || s.includes("\0")) throw new TypeError("Expected a path string");
    return s;
  }
  function normalize(s) {
    const absolute = string(s).startsWith("/");
    const parts = [];
    for (const part of s.split("/")) {
      if (!part || part === ".") continue;
      if (part === "..") {
        if (parts.length && parts[parts.length - 1] !== "..") parts.pop();
        else if (!absolute) parts.push(part);
      } else parts.push(part);
    }
    const result = (absolute ? "/" : "") + parts.join("/");
    return result || ".";
  }
  function resolve(...parts) {
    let current = root;
    for (const part of parts) current = string(part).startsWith("/") ? part : current + "/" + part;
    return normalize(current);
  }
  function local(file) {
    const full = resolve(file);
    if (full === root) return ".";
    if (!full.startsWith(root + "/")) throw new Error("Path outside workspace");
    return full.slice(root.length + 1);
  }
  function basename(p, suffix = "") {
    const name = string(p).replace(/\/+$/, "").split("/").pop();
    return suffix && name.endsWith(suffix) ? name.slice(0, -suffix.length) : name;
  }
  const path = {
    sep: "/", delimiter: ":", normalize, resolve, basename,
    join: (...parts) => normalize(parts.map(string).filter(Boolean).join("/")),
    isAbsolute: p => string(p).startsWith("/"),
    dirname(p) {
      const name = string(p).replace(/\/+$/, "");
      const i = name.lastIndexOf("/");
      return i < 0 ? (p.startsWith("/") ? "/" : ".") : name.slice(0, i) || "/";
    },
    extname(p) {
      const name = basename(p);
      const i = name.lastIndexOf(".");
      return i > 0 && name !== ".." ? name.slice(i) : "";
    },
    relative(from, to) {
      const a = resolve(from).split("/"), b = resolve(to).split("/");
      while (a.length && a[0] === b[0]) { a.shift(); b.shift(); }
      return a.map(() => "..").concat(b).join("/");
    }
  };
  path.posix = path;
  Object.freeze(path);

  function textOnly(options, allowed = []) {
    if (options == null) return;
    if (typeof options === "object" && Object.keys(options).some(k => k !== "encoding" && !allowed.includes(k)))
      throw new Error("Unsupported file option");
    const enc = typeof options === "string" ? options : options.encoding;
    if (enc != null && !/^utf-?8$/i.test(enc)) throw new Error("Only UTF-8 text is supported");
  }
  function readFileSync(file, options) {
    textOnly(options);
    return read(local(file)).content;
  }
  function writeFileSync(file, data, options) {
    textOnly(options);
    if (typeof data !== "string") throw new TypeError("Expected UTF-8 text");
    write(local(file), data);
  }
  function entry(item) {
    return {name: item.name, size: item.size, isDirectory: () => item.isDir, isFile: () => !item.isDir};
  }
  function readdirSync(dir = ".", options) {
    textOnly(options, ["withFileTypes"]);
    return list(local(dir)).map(item => options?.withFileTypes ? entry(item) : item.name);
  }
  function statSync(file) {
    const item = stat(local(file));
    if (!item.exists) throw new Error("File not found: " + file);
    return entry(item);
  }
  // Neo often omits the callback. Return the synchronous result in that case.
  function optionalCallback(fn) {
    return (...args) => {
      if (typeof args[args.length - 1] !== "function") return fn(...args);
      const cb = args.pop();
      let result;
      try { result = fn(...args); } catch (err) { return cb(err); }
      cb(null, result);
    };
  }
  const promises = Object.create(null);
  for (const [name, fn] of Object.entries({readFile: readFileSync, writeFile: writeFileSync,
                                         readdir: readdirSync, stat: statSync})) {
    fs[name + "Sync"] = fn;
    if (name !== "stat") fs[name] = optionalCallback(fn);
    promises[name] = async (...args) => fn(...args);
  }
  fs.promises = Object.freeze(promises);
  fs.existsSync = file => !!stat(local(file)).exists;
  fs.listDirectory = readdirSync;
  const modules = Object.assign(Object.create(null), {fs, "fs/promises": promises, path, "path/posix": path});
  Object.assign(globalThis, {
    global: globalThis, path, process: Object.freeze({cwd: () => root}),
    require(name) {
      const key = string(name).replace(/^node:/, "");
      if (!Object.hasOwn(modules, key)) throw new Error("Unavailable module: " + name);
      return modules[key];
    }
  });
  // JavaScriptCore drains microtasks at the API boundary. There is no event loop.
  return value => {
    if (!(value instanceof Promise)) return null;
    const result = {done: false};
    value.then(v => { result.value = v; result.done = true; },
               e => { result.error = String(e); result.done = true; });
    return result;
  };
})()
