import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./index.css";

// React 앱의 시작점:
// index.html의 <div id="root">를 찾아 App 컴포넌트를 트리에 마운트한다.
ReactDOM.createRoot(document.getElementById("root")).render(
  // StrictMode는 개발 중 잠재 버그를 빨리 찾기 위한 점검 모드다.
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
