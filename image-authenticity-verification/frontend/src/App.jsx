import { useEffect, useState } from 'react'
import './App.css'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [message, setMessage] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  async function predict(event) {
    event.preventDefault()
    if (!file || loading) return
    setLoading(true)
    setMessage('Analyzing image…')
    const body = new FormData()
    body.append('file', file)
    try {
      const response = await fetch('http://127.0.0.1:8000/predict', { method: 'POST', body })
      if (!response.ok) throw new Error(response.status === 400 ? 'Please select a valid image.' : 'Prediction failed.')
      const { label, confidence } = await response.json()
      setMessage(label + ' · Model confidence ' + confidence.toFixed(2) + '%')
    } catch (error) {
      setMessage(error instanceof TypeError ? 'Could not reach the API on port 8000.' : error.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <main>
      <h1>AI image detector</h1>
      <form onSubmit={predict}>
        <label htmlFor="image">Select an image</label>
        <input id="image" type="file" accept="image/*" required disabled={loading}
          onChange={event => { setFile(event.target.files[0] || null); setMessage('') }} />
        {file && preview && <img src={preview} alt="Selected image" />}
        <button disabled={!file || loading}>Analyze image</button>
      </form>
      <p role="status">{message}</p>
    </main>
  )
}
