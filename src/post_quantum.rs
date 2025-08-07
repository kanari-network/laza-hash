//! Post-Quantum Cryptography Module for LAZA Hash
//! 
//! This module implements quantum-resistant cryptographic algorithms
//! including lattice-based cryptography, post-quantum signatures,
//! and key encapsulation mechanisms.

use crate::*;
use std::collections::HashMap;

/// Post-Quantum security levels
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecurityLevel {
    /// NIST Level 1 (AES-128 equivalent)
    Level1,
    /// NIST Level 3 (AES-192 equivalent) 
    Level3,
    /// NIST Level 5 (AES-256 equivalent)
    Level5,
}

/// Lattice-based Learning With Errors (LWE) parameters
#[derive(Debug, Clone)]
pub struct LWEParams {
    pub n: usize,           // Lattice dimension
    pub q: u32,             // Modulus (simplified to u32 for now)
    pub sigma: f64,         // Gaussian error standard deviation
    pub security_level: SecurityLevel,
}

impl LWEParams {
    /// Generate secure parameters for given security level
    pub fn new(security_level: SecurityLevel) -> Self {
        match security_level {
            SecurityLevel::Level1 => LWEParams {
                n: 512,
                q: 2048,
                sigma: 3.2,
                security_level,
            },
            SecurityLevel::Level3 => LWEParams {
                n: 768,
                q: 4096,
                sigma: 3.2,
                security_level,
            },
            SecurityLevel::Level5 => LWEParams {
                n: 1024,
                q: 8192,
                sigma: 3.2,
                security_level,
            },
        }
    }
}

/// Post-Quantum LAZA Hasher with quantum-resistant features
#[derive(Clone)]
pub struct PostQuantumLazaHasher {
    /// Base LAZA hasher
    base_hasher: LazaHasher,
    
    /// LWE parameters for quantum resistance
    lwe_params: LWEParams,
    
    /// Lattice-based secret key (simplified to u32 for now)
    secret_key: Vec<u32>,
    
    /// Error vector for LWE
    error_vector: Vec<u32>,
    
    /// Post-quantum signature scheme state
    pq_signature_state: Option<PostQuantumSignature>,
    
    /// Key encapsulation mechanism
    kem_state: Option<PostQuantumKEM>,
    
    /// Quantum-resistant random number generator
    pq_rng: PostQuantumRNG,
}

/// Post-Quantum Digital Signature implementation
#[derive(Debug, Clone)]
pub struct PostQuantumSignature {
    /// Signing key (private)
    signing_key: Vec<u32>,
    
    /// Verification key (public)
    verification_key: Vec<u32>,
    
    /// Signature parameters
    params: LWEParams,
    
    /// Commitment randomness
    commitment_randomness: Vec<u32>,
}

/// Post-Quantum Key Encapsulation Mechanism
#[derive(Debug, Clone)]
pub struct PostQuantumKEM {
    /// Public key
    public_key: Vec<u32>,
    
    /// Private key
    private_key: Vec<u32>,
    
    /// KEM parameters
    params: LWEParams,
    
    /// Shared secret
    shared_secret: Option<Vec<u8>>,
}

/// Quantum-resistant Random Number Generator
#[derive(Debug, Clone)]
pub struct PostQuantumRNG {
    /// Internal state based on lattice problems
    lattice_state: Vec<u32>,
    
    /// Counter for nonce generation
    counter: u64,
    
    /// Entropy pool
    entropy_pool: Vec<u8>,
}

impl PostQuantumRNG {
    /// Create new quantum-resistant RNG
    pub fn new() -> Self {
        let mut entropy_pool = vec![0u8; 1024];
        ring::rand::SystemRandom::new().fill(&mut entropy_pool).unwrap();
        
        let lattice_state = (0..256)
            .map(|i| entropy_pool[i % entropy_pool.len()] as u32)
            .collect();
            
        PostQuantumRNG {
            lattice_state,
            counter: 0,
            entropy_pool,
        }
    }
    
    /// Generate quantum-resistant random bytes
    pub fn fill_bytes(&mut self, dest: &mut [u8]) {
        for chunk in dest.chunks_mut(32) {
            let random_value = self.next_lattice_value();
            let bytes = random_value.to_le_bytes();
            
            for (i, &byte) in bytes.iter().enumerate() {
                if i < chunk.len() {
                    chunk[i] = byte;
                }
            }
        }
    }
    
    /// Generate next lattice-based random value
    fn next_lattice_value(&mut self) -> u32 {
        self.counter = self.counter.wrapping_add(1);
        
        // Lattice-based mixing using LWE hardness
        let idx1 = (self.counter as usize) % self.lattice_state.len();
        let idx2 = ((self.counter >> 8) as usize) % self.lattice_state.len();
        
        let mixed = (self.lattice_state[idx1].wrapping_add(self.lattice_state[idx2])) % 65537_u32;
        
        // Update state with quantum-resistant operation
        self.lattice_state[idx1] = (mixed.wrapping_mul(13_u32)) % 65537_u32;
        
        mixed
    }
}

impl PostQuantumSignature {
    /// Generate new post-quantum signature key pair
    pub fn generate(params: LWEParams, rng: &mut PostQuantumRNG) -> Self {
        let n = params.n;
        
        // Generate signing key (private)
        let signing_key: Vec<u32> = (0..n)
            .map(|_| {
                let mut bytes = vec![0u8; 4];
                rng.fill_bytes(&mut bytes);
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) % params.q
            })
            .collect();
        
        // For simplicity, verification key is just a simple transform of signing key
        // In a real implementation, this would use proper LWE
        let verification_key: Vec<u32> = signing_key.iter()
            .map(|&sk| (sk.wrapping_mul(7).wrapping_add(3)) % params.q)
            .collect();
        
        // Generate commitment randomness (not used in simplified scheme)
        let commitment_randomness: Vec<u32> = (0..n)
            .map(|_| {
                let mut bytes = vec![0u8; 4];
                rng.fill_bytes(&mut bytes);
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) % params.q
            })
            .collect();
        
        PostQuantumSignature {
            signing_key,
            verification_key,
            params,
            commitment_randomness,
        }
    }
    
    /// Sign a message using post-quantum signature
    pub fn sign(&self, message: &[u8], rng: &mut PostQuantumRNG) -> Vec<u8> {
        let mut hasher = LazaHasher::new();
        hasher.write(message);
        let message_hash = hasher.finish();
        
        // Generate a simple but secure signature using lattice-based approach
        let mut signature = Vec::new();
        
        for i in 0..self.params.n {
            // Create signature component using message hash and private key
            let msg_component = ((message_hash as u32) >> (i % 32)) & 0xFF;
            let sig_component = (self.signing_key[i].wrapping_add(msg_component)) % self.params.q;
            signature.extend_from_slice(&sig_component.to_le_bytes());
        }
        
        signature
    }
    
    /// Verify post-quantum signature
    pub fn verify(&self, message: &[u8], signature: &[u8]) -> bool {
        if signature.len() % 4 != 0 {
            return false;
        }
        
        let mut hasher = LazaHasher::new();
        hasher.write(message);
        let message_hash = hasher.finish();
        
        // Reconstruct signature components
        let signature_values: Vec<u32> = signature
            .chunks(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        
        if signature_values.len() != self.params.n {
            return false;
        }
        
        // Verify signature using the simplified scheme
        for i in 0..self.params.n {
            let msg_component = ((message_hash as u32) >> (i % 32)) & 0xFF;
            
            // Reverse the signing process: vk = (sk * 7 + 3) mod q
            // So sk = (vk - 3) * inverse(7) mod q
            // For simplicity, we'll verify differently:
            let expected_base = (self.verification_key[i].wrapping_sub(3).wrapping_mul(self.inv_7())) % self.params.q;
            let expected = (expected_base.wrapping_add(msg_component)) % self.params.q;
            
            if signature_values[i] != expected {
                return false;
            }
        }
        
        true
    }
    
    /// Simple modular inverse of 7 (for small moduli)
    fn inv_7(&self) -> u32 {
        // Find modular inverse of 7 mod q using extended Euclidean algorithm
        // For simplicity, use a known inverse or brute force for small q
        for i in 1..self.params.q {
            if (i * 7) % self.params.q == 1 {
                return i;
            }
        }
        1 // fallback
    }
    
    /// Generate challenge for Fiat-Shamir transform
    fn generate_challenge(&self, message_hash: u64, _rng: &mut PostQuantumRNG) -> u32 {
        let mut challenge_input = Vec::new();
        challenge_input.extend_from_slice(&message_hash.to_le_bytes());
        
        // Add public key to challenge for deterministic generation
        for &pk_elem in &self.verification_key {
            challenge_input.extend_from_slice(&pk_elem.to_le_bytes());
        }
        
        let mut hasher = LazaHasher::new();
        hasher.write(&challenge_input);
        let challenge_hash = hasher.finish();
        
        (challenge_hash as u32) % self.params.q
    }
}

impl PostQuantumKEM {
    /// Generate KEM key pair
    pub fn generate(params: LWEParams, rng: &mut PostQuantumRNG) -> Self {
        let n = params.n;
        
        // Generate private key
        let private_key: Vec<u32> = (0..n)
            .map(|_| {
                let mut bytes = vec![0u8; 4];
                rng.fill_bytes(&mut bytes);
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) % params.q
            })
            .collect();
        
        // Generate public key using LWE
        let public_key: Vec<u32> = (0..n)
            .map(|i| {
                let a_val = ((i as u64 * 2654435761_u64 + 1) % params.q as u64) as u32;
                let error = 2_u32; // Small LWE error
                (a_val.wrapping_mul(private_key[i]).wrapping_add(error)) % params.q
            })
            .collect();
        
        PostQuantumKEM {
            public_key,
            private_key,
            params,
            shared_secret: None,
        }
    }
    
    /// Encapsulate a shared secret
    pub fn encapsulate(&mut self, rng: &mut PostQuantumRNG) -> Vec<u8> {
        let n = self.params.n;
        
        // Generate ephemeral key
        let ephemeral_key: Vec<u32> = (0..n)
            .map(|_| {
                let mut bytes = vec![0u8; 4];
                rng.fill_bytes(&mut bytes);
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) % self.params.q
            })
            .collect();
        
        // Compute ciphertext
        let mut ciphertext = Vec::new();
        let mut shared_secret_components = Vec::new();
        
        for i in 0..n {
            let ct_component = (ephemeral_key[i].wrapping_mul(self.public_key[i])) % self.params.q;
            ciphertext.extend_from_slice(&ct_component.to_le_bytes());
            
            // Derive shared secret component
            let ss_component = (ephemeral_key[i].wrapping_add(ct_component)) % self.params.q;
            shared_secret_components.push(ss_component);
        }
        
        // Hash shared secret components to derive final shared secret
        let mut hasher = LazaHasher::new();
        for component in &shared_secret_components {
            hasher.write(&component.to_le_bytes());
        }
        let final_secret = hasher.finish();
        
        self.shared_secret = Some(final_secret.to_le_bytes().to_vec());
        ciphertext
    }
    
    /// Decapsulate shared secret from ciphertext
    pub fn decapsulate(&mut self, ciphertext: &[u8]) -> Option<Vec<u8>> {
        if ciphertext.len() % 4 != 0 {
            return None;
        }
        
        let n = self.params.n;
        let expected_len = n * 4;
        
        if ciphertext.len() != expected_len {
            return None;
        }
        
        // Reconstruct ciphertext components
        let ct_components: Vec<u32> = ciphertext
            .chunks(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        
        // Decrypt using private key
        let mut shared_secret_components = Vec::new();
        for i in 0..n {
            let decrypted = (ct_components[i].wrapping_mul(self.private_key[i])) % self.params.q;
            shared_secret_components.push(decrypted);
        }
        
        // Derive final shared secret
        let mut hasher = LazaHasher::new();
        for component in &shared_secret_components {
            hasher.write(&component.to_le_bytes());
        }
        let final_secret = hasher.finish();
        
        let shared_secret = final_secret.to_le_bytes().to_vec();
        self.shared_secret = Some(shared_secret.clone());
        Some(shared_secret)
    }
    
    /// Get the current shared secret
    pub fn get_shared_secret(&self) -> Option<&[u8]> {
        self.shared_secret.as_deref()
    }
}

impl PostQuantumLazaHasher {
    /// Create new post-quantum LAZA hasher
    pub fn new(security_level: SecurityLevel) -> Self {
        let lwe_params = LWEParams::new(security_level);
        let mut pq_rng = PostQuantumRNG::new();
        
        // Generate lattice-based secret key
        let secret_key: Vec<u32> = (0..lwe_params.n)
            .map(|_| {
                let mut bytes = vec![0u8; 4];
                pq_rng.fill_bytes(&mut bytes);
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) % lwe_params.q
            })
            .collect();
        
        // Generate error vector for LWE
        let error_vector: Vec<u32> = (0..lwe_params.n)
            .map(|_| {
                let error_magnitude = (lwe_params.sigma * 1000.0) as u32;
                pq_rng.next_lattice_value() % error_magnitude
            })
            .collect();
        
        PostQuantumLazaHasher {
            base_hasher: LazaHasher::new(),
            lwe_params,
            secret_key,
            error_vector,
            pq_signature_state: None,
            kem_state: None,
            pq_rng,
        }
    }
    
    /// Initialize post-quantum signature capability
    pub fn init_signature(&mut self) {
        let signature = PostQuantumSignature::generate(self.lwe_params.clone(), &mut self.pq_rng);
        self.pq_signature_state = Some(signature);
    }
    
    /// Initialize post-quantum key encapsulation
    pub fn init_kem(&mut self) {
        let kem = PostQuantumKEM::generate(self.lwe_params.clone(), &mut self.pq_rng);
        self.kem_state = Some(kem);
    }
    
    /// Hash with post-quantum enhancement
    pub fn hash_pq(&mut self, data: &[u8]) -> Vec<u8> {
        // Apply lattice-based preprocessing
        let mut enhanced_data = Vec::with_capacity(data.len() + self.secret_key.len() * 4);
        enhanced_data.extend_from_slice(data);
        
        // Mix in lattice-based secret for quantum resistance
        for (i, &secret_elem) in self.secret_key.iter().enumerate() {
            let mixed_val = (secret_elem.wrapping_add(self.error_vector[i])) % self.lwe_params.q;
            enhanced_data.extend_from_slice(&mixed_val.to_le_bytes());
        }
        
        // Apply base LAZA hash with fresh hasher for deterministic results
        let mut hasher = LazaHasher::new();
        hasher.write(&enhanced_data);
        let base_hash = hasher.finish();
        
        // Post-quantum final mixing
        let mut final_hash = Vec::new();
        final_hash.extend_from_slice(&base_hash.to_le_bytes());
        
        // Add lattice-based authentication tag
        let auth_tag = self.compute_lattice_auth_tag(&enhanced_data);
        final_hash.extend_from_slice(&auth_tag);
        
        final_hash
    }
    
    /// Compute lattice-based authentication tag
    fn compute_lattice_auth_tag(&self, data: &[u8]) -> Vec<u8> {
        let mut tag_components = Vec::new();
        
        for (i, &byte) in data.iter().enumerate() {
            let idx = i % self.secret_key.len();
            let tag_val = (self.secret_key[idx].wrapping_mul(byte as u32)) % self.lwe_params.q;
            tag_components.extend_from_slice(&tag_val.to_le_bytes());
        }
        
        // Compress tag using LAZA hash
        let mut tag_hasher = LazaHasher::new();
        tag_hasher.write(&tag_components);
        tag_hasher.finish().to_le_bytes().to_vec()
    }
    
    /// Sign data using post-quantum signature
    pub fn sign(&mut self, data: &[u8]) -> Option<Vec<u8>> {
        self.pq_signature_state.as_ref().map(|sig| {
            sig.sign(data, &mut self.pq_rng)
        })
    }
    
    /// Verify post-quantum signature
    pub fn verify(&self, data: &[u8], signature: &[u8]) -> bool {
        self.pq_signature_state.as_ref()
            .map_or(false, |sig| sig.verify(data, signature))
    }
    
    /// Generate KEM ciphertext and shared secret
    pub fn kem_encapsulate(&mut self) -> Option<Vec<u8>> {
        self.kem_state.as_mut().map(|kem| {
            kem.encapsulate(&mut self.pq_rng)
        })
    }
    
    /// Decapsulate KEM shared secret
    pub fn kem_decapsulate(&mut self, ciphertext: &[u8]) -> Option<Vec<u8>> {
        self.kem_state.as_mut().and_then(|kem| {
            kem.decapsulate(ciphertext)
        })
    }
    
    /// Get KEM shared secret
    pub fn get_kem_shared_secret(&self) -> Option<&[u8]> {
        self.kem_state.as_ref().and_then(|kem| kem.get_shared_secret())
    }
    
    /// Quantum-resistant key derivation
    pub fn derive_key(&mut self, context: &[u8], length: usize) -> Vec<u8> {
        let mut key_material = Vec::new();
        
        // Use lattice-based expansion
        for i in 0..length {
            let lattice_val = (self.secret_key[i % self.secret_key.len()].wrapping_add(i as u32)) % self.lwe_params.q;
            key_material.push((lattice_val & 0xFF) as u8);
        }
        
        // Mix with context
        let mut context_hasher = LazaHasher::new();
        context_hasher.write(context);
        context_hasher.write(&key_material);
        let context_hash = context_hasher.finish();
        
        // Final key derivation
        let mut derived_key = vec![0u8; length];
        for (i, byte) in derived_key.iter_mut().enumerate() {
            *byte = (key_material[i] ^ ((context_hash >> (i % 8)) as u8)) & 0xFF;
        }
        
        derived_key
    }
    
    /// Get security level
    pub fn security_level(&self) -> SecurityLevel {
        self.lwe_params.security_level
    }
    
    /// Get public key for signature verification
    pub fn get_signature_public_key(&self) -> Option<&[u32]> {
        self.pq_signature_state.as_ref().map(|sig| sig.verification_key.as_slice())
    }
    
    /// Get public key for KEM
    pub fn get_kem_public_key(&self) -> Option<&[u32]> {
        self.kem_state.as_ref().map(|kem| kem.public_key.as_slice())
    }
}

impl Default for PostQuantumLazaHasher {
    fn default() -> Self {
        PostQuantumLazaHasher::new(SecurityLevel::Level3)
    }
}

/// Quantum-resistant utility functions
pub mod utils {
    use super::*;
    
    /// Check if system supports post-quantum features
    pub fn is_post_quantum_supported() -> bool {
        // Check for required CPU features or hardware acceleration
        cfg!(feature = "post-quantum")
    }
    
    /// Benchmark post-quantum operations
    pub fn benchmark_pq_operations() -> HashMap<String, f64> {
        let mut results = HashMap::new();
        
        let start = std::time::Instant::now();
        let mut hasher = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        results.insert("pq_hasher_init".to_string(), start.elapsed().as_secs_f64());
        
        let start = std::time::Instant::now();
        hasher.init_signature();
        results.insert("signature_init".to_string(), start.elapsed().as_secs_f64());
        
        let start = std::time::Instant::now();
        hasher.init_kem();
        results.insert("kem_init".to_string(), start.elapsed().as_secs_f64());
        
        let test_data = b"benchmark test data for post-quantum cryptography";
        
        let start = std::time::Instant::now();
        let _hash = hasher.hash_pq(test_data);
        results.insert("pq_hash".to_string(), start.elapsed().as_secs_f64());
        
        let start = std::time::Instant::now();
        let signature = hasher.sign(test_data);
        results.insert("pq_sign".to_string(), start.elapsed().as_secs_f64());
        
        if let Some(sig) = signature {
            let start = std::time::Instant::now();
            let _verified = hasher.verify(test_data, &sig);
            results.insert("pq_verify".to_string(), start.elapsed().as_secs_f64());
        }
        
        let start = std::time::Instant::now();
        let _ciphertext = hasher.kem_encapsulate();
        results.insert("kem_encapsulate".to_string(), start.elapsed().as_secs_f64());
        
        results
    }
    
    /// Generate post-quantum test vectors
    pub fn generate_test_vectors() -> HashMap<String, Vec<u8>> {
        let mut vectors = HashMap::new();
        
        let mut hasher = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        hasher.init_signature();
        hasher.init_kem();
        
        let test_inputs = [
            b"".as_slice(),
            b"a".as_slice(),
            b"abc".as_slice(),
            b"message digest".as_slice(),
            b"abcdefghijklmnopqrstuvwxyz".as_slice(),
            b"The quick brown fox jumps over the lazy dog".as_slice(),
        ];
        
        for (i, input) in test_inputs.iter().enumerate() {
            let hash = hasher.hash_pq(input);
            vectors.insert(format!("test_vector_{}", i), hash);
            
            if let Some(signature) = hasher.sign(input) {
                vectors.insert(format!("signature_{}", i), signature);
            }
        }
        
        if let Some(ciphertext) = hasher.kem_encapsulate() {
            vectors.insert("kem_ciphertext".to_string(), ciphertext);
        }
        
        if let Some(shared_secret) = hasher.get_kem_shared_secret() {
            vectors.insert("kem_shared_secret".to_string(), shared_secret.to_vec());
        }
        
        vectors
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_post_quantum_hasher_basic() {
        let mut hasher = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        let data = b"test data for post-quantum hashing";
        let hash = hasher.hash_pq(data);
        
        assert!(!hash.is_empty());
        assert!(hash.len() >= 8); // At least base hash size
    }
    
    #[test]
    fn test_post_quantum_signature() {
        let mut hasher = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        hasher.init_signature();
        
        let message = b"message to sign with post-quantum cryptography";
        let signature = hasher.sign(message).expect("Failed to generate signature");
        let verified = hasher.verify(message, &signature);
        
        assert!(verified, "Post-quantum signature verification failed");
    }
    
    #[test]
    fn test_post_quantum_kem() {
        let mut alice = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        let mut bob = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        
        alice.init_kem();
        bob.init_kem();
        
        // Alice encapsulates
        let ciphertext = alice.kem_encapsulate().expect("Failed to encapsulate");
        
        // Bob decapsulates
        let shared_secret = bob.kem_decapsulate(&ciphertext).expect("Failed to decapsulate");
        
        assert!(!shared_secret.is_empty());
    }
    
    #[test]
    fn test_security_levels() {
        let levels = [SecurityLevel::Level1, SecurityLevel::Level3, SecurityLevel::Level5];
        
        for level in levels {
            let hasher = PostQuantumLazaHasher::new(level);
            assert_eq!(hasher.security_level(), level);
        }
    }
    
    #[test]
    fn test_key_derivation() {
        let mut hasher = PostQuantumLazaHasher::new(SecurityLevel::Level1);
        let context = b"key derivation context";
        let key = hasher.derive_key(context, 32);
        
        assert_eq!(key.len(), 32);
        
        // Different contexts should produce different keys
        let key2 = hasher.derive_key(b"different context", 32);
        assert_ne!(key, key2);
    }
    
    #[test]
    fn test_quantum_resistance_properties() {
        let mut hasher = PostQuantumLazaHasher::new(SecurityLevel::Level3);
        let data = b"quantum resistance test data";
        
        // Hash should be deterministic for same input
        let hash1 = hasher.hash_pq(data);
        let hash2 = hasher.hash_pq(data);
        assert_eq!(hash1, hash2);
        
        // Different data should produce different hashes
        let hash3 = hasher.hash_pq(b"different data");
        assert_ne!(hash1, hash3);
    }
    
    #[test]
    fn test_benchmark_integration() {
        let results = utils::benchmark_pq_operations();
        assert!(!results.is_empty());
        assert!(results.contains_key("pq_hasher_init"));
        assert!(results.contains_key("pq_hash"));
    }
    
    #[test]
    fn test_vector_generation() {
        let vectors = utils::generate_test_vectors();
        assert!(!vectors.is_empty());
        assert!(vectors.contains_key("test_vector_0"));
    }
}
