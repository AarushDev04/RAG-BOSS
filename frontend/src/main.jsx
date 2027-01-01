import React from 'react'
import { createRoot } from 'react-dom/client'

function App() {
  return (
    <main>
      <h1>RAG BOSS</h1>
      <p>RAG pipeline auditing dashboard</p>
    </main>
  )
}

createRoot(document.getElementById('root')).render(<App />)
