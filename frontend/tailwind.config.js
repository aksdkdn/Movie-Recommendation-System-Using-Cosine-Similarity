/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#101114",
        mint: "#8ef9c6",
        ember: "#ff9f6a",
        fog: "#f5f8ff"
      },
      fontFamily: {
        display: ["'DM Serif Display'", "serif"],
        body: ["'Space Grotesk'", "sans-serif"]
      },
      boxShadow: {
        card: "0 18px 40px rgba(6, 16, 20, 0.25)"
      }
    },
  },
  plugins: [],
};
